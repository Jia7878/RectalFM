import argparse
import copy
import json
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler

from .data import Exams, ResumableBatchSampler, collate_exams
from .fused_training import DROPOUT, SELECTION
from .joint import (
    JointModel,
    joint_step,
    make_dino_teacher,
    optimizer_groups,
    update_dino_teacher,
)
from .loading import backbone_config
from .query_fusion import adapt_model
from .query_fusion_training import query_fusion_step
from .schedule import early_stop_update, learning_rate
from .train import restore_rng, rng_state
from .utils import checksum, seed_all, write_json
from .validation import validate


def checkpoint_stage(state):
    return "query" if "encoder.queries" in state["model"] else "base"


def save_checkpoint(
    path, model, teacher, center, optimizer, cfg, progress, manifest_hash
):
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            teacher=teacher.state_dict(),
            center=center,
            optimizer=optimizer.state_dict(),
            config=cfg,
            rng=rng_state(),
            manifest_sha256=manifest_hash,
            world_size=1,
            **progress,
        ),
        temporary,
    )
    os.replace(temporary, path)


def check_configuration(cfg, previous, resume):
    for key in (
        "seed",
        "modalities",
        "image_size",
        "slice_chunk",
        "joint",
        "training",
        "ibot",
        "structure_schema",
        "structure_excluded_labels",
        "modality_dropout",
        "checkpoint_selection",
    ):
        if cfg.get(key) != previous.get(key):
            raise ValueError("Checkpoint configuration differs: " + key)
    for key in ("text", "model"):
        a, b = copy.deepcopy(cfg[key]), copy.deepcopy(previous[key])
        ignored = (
            {"name"}
            if key == "text"
            else {"backbone_path", "backbone_config", "random_init"}
        )
        if not resume and key == "model":
            ignored |= {
                "aggregation_variant",
                "region_grid",
                "query_count",
                "query_sequence_batch",
            }
        for field in ignored:
            a.pop(field, None)
            b.pop(field, None)
        if a != b:
            raise ValueError("Checkpoint configuration differs: " + key)


def build_training_state(cfg, device, state=None, initialize=False):
    construction = copy.deepcopy(cfg)
    construction["model"]["random_init"] = state is not None
    model = JointModel(construction, with_text=cfg["joint"]["clip_weight"] != 0).to(
        device
    )
    progress = dict(
        epoch=0,
        next_batch=0,
        step=0,
        best_val=float("inf"),
        best_epoch=0,
        best_step=0,
        bad_epochs=0,
    )
    if initialize:
        model.load_state_dict(state["model"], strict=True)
        previous_optimizer = torch.optim.AdamW(optimizer_groups(model, cfg))
        previous_optimizer.load_state_dict(state["optimizer"])
        optimizer, _ = adapt_model(model, cfg, previous_optimizer)
        progress.update(epoch=state["epoch"], step=state["step"])
    else:
        if cfg["training_stage"] == "query":
            optimizer, _ = adapt_model(model, cfg)
        else:
            optimizer = torch.optim.AdamW(optimizer_groups(model, cfg))
        if state is not None:
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            progress.update({key: state[key] for key in progress if key in state})
    teacher = make_dino_teacher(model)
    center = torch.zeros(1, cfg["joint"]["prototypes"], device=device)
    if state is not None:
        teacher.load_state_dict(state["teacher"], strict=True)
        center.copy_(state["center"].to(device))
        saved_rng = state["rng"][0] if isinstance(state["rng"], list) else state["rng"]
        restore_rng(saved_rng)
    return model, teacher, center, optimizer, progress


def make_loaders(cfg, device):
    common = dict(size=cfg["image_size"], geometry=True, spatial_coverage=True)
    train = Exams(cfg["manifest"], "pretrain_train", **common)
    val = Exams(cfg["manifest"], "pretrain_val", **common)
    if not len(train) or not len(val):
        raise ValueError(
            "Both pretrain_train and pretrain_val must contain axial T2 examinations"
        )
    if {r["patient_id"] for r in train.rows} & {r["patient_id"] for r in val.rows}:
        raise ValueError("Training and validation patients must be disjoint")
    rows = train.rows + val.rows
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Examination IDs must be unique")
    if any(r.get("downstream") for r in rows):
        raise ValueError("Remove downstream examinations from the pretraining manifest")
    if any(not set(r["prepared"]).issubset(cfg["modalities"]) for r in rows):
        raise ValueError("Unknown modality in the prepared manifest")
    sampler = DistributedSampler(
        train, num_replicas=1, rank=0, shuffle=True, seed=cfg["seed"]
    )
    batches = ResumableBatchSampler(
        sampler, cfg["training"]["exam_batch_per_gpu"], drop_last=False
    )
    options = dict(
        num_workers=cfg["workers"],
        collate_fn=collate_exams,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    if cfg["workers"]:
        options.update(persistent_workers=True, prefetch_factor=1)
    training = DataLoader(train, batch_sampler=batches, **options)
    validation = DataLoader(
        val, batch_size=cfg["training"]["exam_batch_per_gpu"], **options
    )
    return training, validation, sampler, batches


def main():
    parser = argparse.ArgumentParser(
        description="Train RectalFM on prepared MRI examinations"
    )
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--manifest")
    parser.add_argument("--output")
    parser.add_argument("--stage", choices=["base", "query"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume")
    source.add_argument("--init-checkpoint")
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error(
            "This entry point supports a single process; do not launch with torchrun"
        )
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    cfg = json.loads(Path(args.config).read_text())
    cfg["manifest"] = args.manifest or cfg["manifest"]
    cfg["work_root"] = args.output or cfg["work_root"]
    cfg["model"]["backbone_config"] = backbone_config(cfg)
    if cfg["modality_dropout"] != DROPOUT or cfg["checkpoint_selection"] != SELECTION:
        raise ValueError("Unsupported modality dropout or validation policy")
    if (
        cfg["structure_schema"] != "report13"
        or cfg["model"]["architecture"] != "fused_dinov2"
    ):
        raise ValueError("Training requires fused_dinov2 with report13 supervision")
    if cfg.get("modality_consistency", {}).get("enabled"):
        raise ValueError("Modality consistency is not part of this training recipe")
    manifest_hash = checksum(cfg["manifest"])
    state = None
    if args.resume or args.init_checkpoint:
        state = torch.load(
            args.resume or args.init_checkpoint,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        if state["manifest_sha256"] != manifest_hash or state.get("world_size", 1) != 1:
            raise ValueError(
                "Continuation requires the same manifest and single-process checkpoint"
            )
        stage = checkpoint_stage(state)
        if args.init_checkpoint and (stage != "base" or state["next_batch"] != 0):
            raise ValueError(
                "Query initialization requires a base checkpoint at an epoch boundary"
            )
        if args.resume and args.stage is not None and args.stage != stage:
            raise ValueError("--stage does not match the resumed checkpoint")
        cfg["training_stage"] = stage if args.resume else "query"
    else:
        cfg["training_stage"] = args.stage or "query"
    if args.init_checkpoint and args.stage == "base":
        parser.error("--init-checkpoint starts the query stage")
    if cfg["training_stage"] == "query":
        cfg["model"]["aggregation_variant"] = "cls16_query_v1"
    else:
        cfg["model"].pop("aggregation_variant", None)
    if state is not None:
        check_configuration(cfg, state["config"], resume=bool(args.resume))
    output = Path(cfg["work_root"])
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(output.iterdir()):
        raise ValueError("Use a new output directory or resume an existing checkpoint")
    seed_all(cfg["seed"])
    training, validation, sampler, batches = make_loaders(cfg, device)
    per_epoch = len(batches)
    if (
        state is not None
        and state["step"] != state["epoch"] * per_epoch + state["next_batch"]
    ):
        raise ValueError(
            "Checkpoint progress does not match the current batch schedule"
        )
    model, teacher, center, optimizer, progress = build_training_state(
        cfg, device, state, bool(args.init_checkpoint)
    )
    del state
    write_json(output / "config.json", cfg)
    save = lambda path: save_checkpoint(
        path, model, teacher, center, optimizer, cfg, progress, manifest_hash
    )
    step_function = (
        query_fusion_step if cfg["training_stage"] == "query" else joint_step
    )
    last = output / "last.pt"
    epochs = cfg["joint"]["epochs"]
    stop_epoch = min(
        epochs, args.stop_after_epoch if args.stop_after_epoch is not None else epochs
    )
    executed = 0
    if progress["bad_epochs"] >= cfg["joint"]["patience"]:
        return
    for epoch in range(progress["epoch"], stop_epoch):
        sampler.set_epoch(epoch)
        batches.start_batch = (
            progress["next_batch"] if epoch == progress["epoch"] else 0
        )
        model.train()
        teacher.eval()
        for index, batch in enumerate(training, start=batches.start_batch):
            optimizer.zero_grad(set_to_none=True)
            learning_rate(optimizer, progress["step"], per_epoch, epochs)
            metrics = step_function(
                model, teacher, center, batch, cfg, device, progress["step"], per_epoch
            )
            if not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError("Nonfinite training objective")
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            update_dino_teacher(teacher, model, cfg["joint"]["ema_decay"])
            progress.update(
                epoch=epoch, next_batch=index + 1, step=progress["step"] + 1
            )
            executed += 1
            record = dict(
                epoch=epoch + 1, step=progress["step"], grad_norm=float(norm), **metrics
            )
            with (output / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            if executed == 1 or progress["step"] % cfg["training"]["log_steps"] == 0:
                print(json.dumps(record), flush=True)
            if progress["step"] % cfg["training"]["checkpoint_steps"] == 0:
                save(last)
            if args.max_steps is not None and executed >= args.max_steps:
                save(last)
                return
        metrics = validate(model, validation, cfg, device)
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("Nonfinite validation objective")
        improved, stop = early_stop_update(
            progress, metrics["loss"], epoch + 1, cfg["joint"]["patience"]
        )
        if improved:
            progress["best_step"] = progress["step"]
        progress.update(epoch=epoch + 1, next_batch=0)
        save(last)
        snapshot = output / f"epoch{epoch + 1:03d}.pt"
        snapshot.unlink(missing_ok=True)
        os.link(last, snapshot)
        if improved:
            best = output / "best.pt"
            best.unlink(missing_ok=True)
            os.link(last, best)
        record = dict(
            event="validation", epoch=epoch + 1, step=progress["step"], **metrics
        )
        with (output / "validation.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if stop:
            break


if __name__ == "__main__":
    main()
