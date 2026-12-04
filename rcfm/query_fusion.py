from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .fused_model import FusedDINOEncoder


class QueryBlock(nn.Module):

    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        (self.heads, self.dropout) = (heads, dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, queries, memory, coverage):
        (b, m, d) = memory.shape
        valid = coverage > 0
        if not valid.any(1).all():
            raise ValueError("Every sequence needs a valid token")
        memory = memory.masked_fill(~valid[..., None], 0)
        q = F.linear(self.norm1(queries), self.qkv.weight[:d], self.qkv.bias[:d])
        kv = F.linear(self.norm1(memory), self.qkv.weight[d:], self.qkv.bias[d:])
        q = q.view(b, -1, self.heads, d // self.heads).transpose(1, 2)
        (k, v) = (
            kv.view(b, m, 2, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        bias = coverage.clamp_min(1e-06).log().masked_fill(~valid, -torch.inf)
        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        a = self.proj(a.transpose(1, 2).reshape(b, -1, d))
        queries = queries + F.dropout(a, p=self.dropout, training=self.training)
        return queries + F.dropout(
            self.mlp(self.norm2(queries)), p=self.dropout, training=self.training
        )


class QueryFusionEncoder(FusedDINOEncoder):

    def __init__(self, cfg, base=None):
        nn.Module.__init__(self)
        base = FusedDINOEncoder(cfg) if base is None else base
        c = cfg["model"]
        (self.modalities, self.chunk, self.dim) = (
            base.modalities,
            base.chunk,
            base.dim,
        )
        self.region_grid = int(c.get("region_grid", 4))
        self.query_count = int(c.get("query_count", 16))
        self.sequence_batch = int(c.get("query_sequence_batch", 8))
        self.backbone = base.backbone
        self.register_buffer("image_mean", base.image_mean)
        self.register_buffer("image_std", base.image_std)
        for name in (
            "projection",
            "position",
            "modality",
            "fuse_token",
            "fusion_blocks",
            "fusion_norm",
        ):
            setattr(self, name, getattr(base, name))
        (d, heads) = (self.dim, c.get("aggregation_heads", 12))
        (hidden, drop) = (
            c.get("aggregation_ff", 4 * d),
            c.get("aggregation_dropout", 0.1),
        )
        self.query_blocks = nn.ModuleList(
            [
                QueryBlock(d, heads, hidden, drop)
                for _ in range(c.get("sequence_layers", 2))
            ]
        )
        for new, old in zip(self.query_blocks, base.sequence_blocks):
            new.load_state_dict(old.state_dict(), strict=True)
        self.query_norm = base.sequence_norm
        self.readout = QueryBlock(d, heads, hidden, drop)
        self.readout.load_state_dict(base.sequence_blocks[-1].state_dict(), strict=True)
        self.readout_norm = copy.deepcopy(base.sequence_norm)
        self.queries = nn.Parameter(torch.empty(1, self.query_count, d))
        self.readout_query = nn.Parameter(torch.empty(1, 1, d))
        self.token_kind = nn.Parameter(torch.empty(2, d))
        self.spatial_position = nn.Linear(2, d, bias=False)
        for p in (
            self.queries,
            self.readout_query,
            self.token_kind,
            self.spatial_position.weight,
        ):
            nn.init.normal_(p, std=0.02)
        xy = (
            torch.arange(self.region_grid, dtype=torch.float32) + 0.5
        ) / self.region_grid * 2 - 1
        (yy, xx) = torch.meshgrid(xy, xy, indexing="ij")
        coords = torch.cat(
            [torch.zeros(1, 2), torch.stack([xx.flatten(), yy.flatten()], -1)]
        )
        self.register_buffer("region_coordinates", coords)

    def encode_main_slices(self, pixels, spatial_coverage):
        rgb = (pixels.expand(-1, 3, -1, -1) - self.image_mean) / self.image_std
        tokens = self.backbone(pixel_values=rgb).last_hidden_state.float()
        patch = self.backbone.config.patch_size
        (h, w) = (pixels.shape[-2] // patch, pixels.shape[-1] // patch)
        if tokens.shape[1] != 1 + h * w:
            raise ValueError("Expected DINOv2 CLS followed by a spatial patch grid")
        if spatial_coverage.shape != pixels.shape:
            raise ValueError("Spatial coverage must match slice pixels")
        patches = tokens[:, 1:].transpose(1, 2).reshape(len(pixels), -1, h, w)
        coverage = F.avg_pool2d(spatial_coverage.float(), patch, stride=patch)
        numerator = F.adaptive_avg_pool2d(patches * coverage, self.region_grid)
        denominator = F.adaptive_avg_pool2d(coverage, self.region_grid)
        pooled = (numerator / denominator.clamp_min(1e-06)).masked_fill(
            denominator == 0, 0
        )
        return torch.cat([tokens[:, :1], pooled.flatten(2).transpose(1, 2)], 1)

    def _pool_token_sequences(self, features, positions, coverage):
        with torch.autocast(device_type=features.device.type, enabled=False):
            (features, positions, coverage) = (
                features.float(),
                positions.float(),
                coverage.float(),
            )
            if features.ndim != 4 or features.shape[2] != 1 + self.region_grid**2:
                raise ValueError("Expected CLS plus the regional grid per slice")
            valid = coverage > 0
            features = features.masked_fill(~valid[..., None], 0)
            positions = positions.masked_fill(~valid.any(-1), 0)
            z = self.projection(features)
            p = torch.stack(
                [
                    positions,
                    torch.sin(math.pi * positions),
                    torch.cos(math.pi * positions),
                ],
                -1,
            )
            z = z + self.position(p)[:, :, None, :]
            kinds = torch.cat(
                [
                    self.token_kind[:1],
                    self.token_kind[1:].expand(self.region_grid**2, -1),
                ]
            )
            z = (
                z
                + self.spatial_position(self.region_coordinates)[None, None]
                + kinds[None, None]
            )
            z = z.masked_fill(~valid[..., None], 0).flatten(1, 2)
            cov = coverage.flatten(1, 2)
            q = self.queries.expand(len(z), -1, -1)
            for block in self.query_blocks:
                q = block(q, z, cov)
            q = self.query_norm(q)
            out = self.readout(
                self.readout_query.expand(len(z), -1, -1),
                q,
                torch.ones(q.shape[:2], device=q.device),
            )
            return self.readout_norm(out[:, 0]).float()

    def pool_modalities(self, features, exams):
        entries = [
            (i, m, e) for (i, exam) in enumerate(exams) for (m, e) in exam.items()
        ]
        if not entries or any(("t2_ax" not in e for e in exams)):
            raise ValueError("Every examination must contain axial T2")
        lengths = [len(e["pixels"]) for (_, _, e) in entries]
        if sum(lengths) != len(features) or any((n == 0 for n in lengths)):
            raise ValueError(
                "Regional feature cache does not match examination lengths"
            )
        sequences = features.split(lengths)
        positions = [e["positions"] for (_, _, e) in entries]
        coverages = []
        for _, _, entry in entries:
            mask = entry["spatial_coverage"].float()
            local = F.adaptive_avg_pool2d(mask, self.region_grid).flatten(1)
            coverages.append(torch.cat([entry["coverage"].float()[:, None], local], -1))
        order = sorted(range(len(entries)), key=lambda i: (lengths[i], i))
        pooled = {}
        for start in range(0, len(order), self.sequence_batch):
            ids = order[start : start + self.sequence_batch]
            values = self._pool_token_sequences(
                pad_sequence([sequences[i] for i in ids], batch_first=True),
                pad_sequence([positions[i] for i in ids], batch_first=True),
                pad_sequence([coverages[i] for i in ids], batch_first=True),
            )
            pooled.update(zip(ids, values))
        lookup = {(i, m): k for (k, (i, m, e)) in enumerate(entries)}
        zero = features.new_zeros(self.dim)
        tokens = torch.stack(
            [
                torch.stack(
                    [
                        pooled[lookup[i, m]] if (i, m) in lookup else zero
                        for m in self.modalities
                    ]
                )
                for i in range(len(exams))
            ]
        )
        present = torch.tensor(
            [[m in exam for m in self.modalities] for exam in exams],
            device=features.device,
            dtype=torch.bool,
        )
        return (tokens, present)

    def encode_modalities(self, exams):
        pixels = torch.cat([e["pixels"] for exam in exams for e in exam.values()])
        masks = torch.cat(
            [e["spatial_coverage"] for exam in exams for e in exam.values()]
        )
        features = torch.cat(
            [
                self.encode_main_slices(p, m)
                for (p, m) in zip(pixels.split(self.chunk), masks.split(self.chunk))
            ]
        )
        return self.pool_modalities(features, exams)


def adapt_model(model, cfg, previous_optimizer=None):
    from .joint import optimizer_groups

    before = {id(p): name for (name, p) in model.named_parameters()}
    device = next(model.parameters()).device
    model.encoder = QueryFusionEncoder(cfg, base=model.encoder).to(device)
    optimizer = torch.optim.AdamW(optimizer_groups(model, cfg))
    (reused, fresh) = ([], [])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in before:
            reused.append(name)
            if previous_optimizer is not None and p in previous_optimizer.state:
                optimizer.state[p] = previous_optimizer.state[p]
        else:
            fresh.append(name)
    return (
        optimizer,
        dict(
            reused_parameter_names=reused,
            new_parameter_names=fresh,
            original_per_slice_pooler_replaced=True,
            query_block_initialization="weights copied from original sequence Transformer blocks",
            new_optimizer_states="empty Adam moments for newly created Parameters",
        ),
    )
