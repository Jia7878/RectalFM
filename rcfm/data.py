from __future__ import annotations
from collections import OrderedDict
from itertools import islice
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, BatchSampler
from .utils import read_jsonl


class ResumableBatchSampler(BatchSampler):
    start_batch = 0

    def __iter__(self):
        return islice(super().__iter__(), self.start_batch, None)

    def __len__(self):
        return max(0, super().__len__() - self.start_batch)


def resize_physical(slice_, spacing, size=224, mode="bilinear"):
    x = torch.as_tensor(np.array(slice_, dtype=np.float32, copy=True))[None, None]
    physical = np.asarray(x.shape[-2:]) * np.asarray(spacing)
    shape = np.maximum(1, np.round(physical / physical.max() * size).astype(int))
    x = F.interpolate(
        x,
        size=tuple(shape),
        mode=mode,
        **{"align_corners": False} if mode == "bilinear" else {},
    )
    (dh, dw) = (size - shape[0], size - shape[1])
    return F.pad(x[0], (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))


class VolumeCache:

    def __init__(self, max_open=32):
        self.volumes = OrderedDict()
        self.max_open = max_open

    def get(self, path):
        if path not in self.volumes:
            source = Path(path)
            local_root = os.environ.get("RCFM_VOLUME_CACHE")
            if local_root:
                local = Path(local_root) / source.parent.name / source.name
                if local.exists():
                    source = local
            self.volumes[path] = np.load(source, mmap_mode="r")
            if len(self.volumes) > self.max_open:
                self.volumes.popitem(last=False)
        self.volumes.move_to_end(path)
        return self.volumes[path]


def get_slice(cache, entry, index, size=224, mask=False):
    volume = cache.get(entry["coverage" if mask else "volume"])
    plane = np.take(volume, index, axis=entry["axis"])
    return resize_physical(
        plane, entry["plane_spacing"], size, "nearest" if mask else "bilinear"
    )


class Exams(Dataset):

    def __init__(self, path, split, size=224, geometry=False, spatial_coverage=False):
        rows = (
            read_jsonl(path)
            if isinstance(path, (str, bytes)) or hasattr(path, "__fspath__")
            else path
        )
        splits = {split} if isinstance(split, str) else set(split)
        self.rows = [
            r
            for r in rows
            if r["split"] in splits and r.get("prepared", {}).get("t2_ax")
        ]
        self.size = size
        self.geometry = geometry
        self.spatial_coverage = spatial_coverage
        self.cache = VolumeCache()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images = {
            m: torch.stack(
                [get_slice(self.cache, e, i, self.size) for i in e["indices"]]
            )
            for (m, e) in row["prepared"].items()
        }
        if self.geometry:
            for m, e in row["prepared"].items():
                volume = self.cache.get(e["coverage"])
                other = tuple((i for i in range(3) if i != e["axis"]))
                coverage = (
                    np.asarray(volume).mean(axis=other)[e["indices"]].astype(np.float32)
                )
                spacing = float(
                    np.linalg.norm(np.asarray(row["affine"])[:3, e["axis"]])
                )
                positions = (
                    (np.asarray(e["indices"]) - (volume.shape[e["axis"]] - 1) / 2)
                    * spacing
                    / 100.0
                )
                images[m] = {
                    "pixels": images[m],
                    "coverage": torch.from_numpy(coverage),
                    "positions": torch.tensor(positions, dtype=torch.float32),
                }
                if self.spatial_coverage:
                    images[m]["spatial_coverage"] = torch.stack(
                        [
                            get_slice(self.cache, e, i, self.size, mask=True)
                            for i in e["indices"]
                        ]
                    )
        return {"images": images, "row": row}


def collate_exams(batch):
    return batch
