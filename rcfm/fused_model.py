import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .ppt_model import DINOEncoderBase


class MaskedBlock(nn.Module):

    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("Attention width must be divisible by its head count")
        self.heads = heads
        self.dropout = dropout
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

    def forward(self, x, valid):
        (b, n, d) = x.shape
        x = x.masked_fill(~valid[..., None], 0)
        (q, k, v) = (
            self.qkv(self.norm1(x))
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + F.dropout(
            self.proj(a.transpose(1, 2).reshape(b, n, d)),
            p=self.dropout,
            training=self.training,
        )
        x = x + F.dropout(
            self.mlp(self.norm2(x)), p=self.dropout, training=self.training
        )
        return x.masked_fill(~valid[..., None], 0)


class FusedDINOEncoder(DINOEncoderBase):

    def __init__(self, cfg):
        super().__init__(cfg)
        c = cfg["model"]
        self.dim = c["dim"]
        if self.dim != c["sequence_dim"]:
            raise ValueError("The sequence and fused widths must match")
        if c.get("aggregation_precision", "float32") != "float32":
            raise ValueError(
                "Hierarchical aggregation requires float32 for padding stability"
            )
        if "t2_ax" not in self.modalities:
            raise ValueError("The fused protocol requires axial T2")
        d = self.dim
        (h, ff, drop) = (
            c.get("aggregation_heads", 12),
            c.get("aggregation_ff", 4 * d),
            c.get("aggregation_dropout", 0.1),
        )
        self.projection = nn.Sequential(
            nn.LayerNorm(self.backbone.config.hidden_size),
            nn.Linear(self.backbone.config.hidden_size, d),
        )
        self.position = nn.Linear(3, d, bias=False)
        self.sequence_blocks = nn.ModuleList(
            [MaskedBlock(d, h, ff, drop) for _ in range(c.get("sequence_layers", 2))]
        )
        self.sequence_norm = nn.LayerNorm(d)
        self.slice_score = nn.Sequential(
            nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1, bias=False)
        )
        self.modality = nn.Parameter(torch.empty(len(self.modalities), d))
        self.fuse_token = nn.Parameter(torch.empty(1, 1, d))
        self.fusion_blocks = nn.ModuleList(
            [MaskedBlock(d, h, ff, drop) for _ in range(c.get("fusion_layers", 2))]
        )
        self.fusion_norm = nn.LayerNorm(d)
        nn.init.normal_(self.modality, std=0.02)
        nn.init.normal_(self.fuse_token, std=0.02)

    def pool_slices(self, features, positions, coverage, valid=None):
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self._pool_slices(
                features.float(), positions.float(), coverage.float(), valid
            )

    def _pool_slices(self, features, positions, coverage, valid=None):
        valid = coverage > 0 if valid is None else valid.bool() & (coverage > 0)
        if not valid.any(1).all():
            raise ValueError("Each present modality needs at least one covered slice")
        features = features.masked_fill(~valid[..., None], 0)
        positions = positions.masked_fill(~valid, 0)
        z = self.projection(features)
        p = torch.stack(
            [
                positions,
                torch.sin(torch.pi * positions),
                torch.cos(torch.pi * positions),
            ],
            -1,
        )
        z = z + self.position(p.to(z.dtype))
        for block in self.sequence_blocks:
            z = block(z, valid)
        z = self.sequence_norm(z).masked_fill(~valid[..., None], 0)
        scores = (
            self.slice_score(z).squeeze(-1).float()
            + coverage.float().clamp_min(1e-06).log()
        )
        weights = scores.masked_fill(~valid, -torch.inf).softmax(1)
        return (z.float() * weights[..., None]).sum(1)

    def pool_modalities(self, features, exams):
        entries = [
            (i, m, e) for (i, exam) in enumerate(exams) for (m, e) in exam.items()
        ]
        if not entries or any(("t2_ax" not in e for e in exams)):
            raise ValueError("Every examination must contain axial T2")
        if any((m not in self.modalities for (_, m, _) in entries)):
            raise ValueError("Unknown modality")
        lengths = [len(e["pixels"]) for (_, _, e) in entries]
        if any((n == 0 for n in lengths)) or sum(lengths) != len(features):
            raise ValueError("Slice cache does not match examination lengths")
        sequences = pad_sequence(features.split(lengths), batch_first=True)
        positions = pad_sequence(
            [e["positions"] for (_, _, e) in entries], batch_first=True
        )
        coverage = pad_sequence(
            [e["coverage"] for (_, _, e) in entries], batch_first=True
        )
        pooled = self.pool_slices(sequences, positions, coverage)
        lookup = {(i, m): j for (j, (i, m, _)) in enumerate(entries)}
        zero = pooled.new_zeros(self.dim)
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
        features = torch.cat([self.encode_slices(p) for p in pixels.split(self.chunk)])
        return self.pool_modalities(features, exams)

    def fuse_modalities(self, tokens, present, keep=None):
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            return self._fuse_modalities(tokens.float(), present, keep)

    def _fuse_modalities(self, tokens, present, keep=None):
        if tokens.ndim != 3 or tokens.shape[1:] != (len(self.modalities), self.dim):
            raise ValueError("Expected modality tokens [B,M,D]")
        if present.shape != tokens.shape[:2]:
            raise ValueError("Expected presence mask [B,M]")
        valid = present.bool() if keep is None else present.bool() & keep.bool()
        if not valid[:, self.modalities.index("t2_ax")].all():
            raise ValueError("Fusion must retain axial T2")
        z = tokens.masked_fill(~valid[..., None], 0) + self.modality[None]
        z = z.masked_fill(~valid[..., None], 0)
        z = torch.cat([self.fuse_token.expand(len(tokens), -1, -1), z], dim=1)
        valid = torch.cat(
            [torch.ones(len(tokens), 1, device=z.device, dtype=torch.bool), valid],
            dim=1,
        )
        for block in self.fusion_blocks:
            z = block(z, valid)
        return self.fusion_norm(z[:, 0]).float()

    def fuse_views(self, tokens, present, keeps=None):
        full = self.fuse_modalities(tokens, present)
        if keeps is None:
            return (full, full)
        if isinstance(keeps, torch.Tensor):
            keep = keeps.to(device=present.device, dtype=torch.bool)
        else:
            keep = torch.tensor(
                [[m in k for m in self.modalities] for k in keeps],
                device=present.device,
                dtype=torch.bool,
            )
        keep = keep & present
        changed = (keep != present).any(1).nonzero(as_tuple=True)[0]
        if not len(changed):
            return (full, full)
        dropped = self.fuse_modalities(tokens[changed], present[changed], keep[changed])
        return (full, full.index_copy(0, changed, dropped))

    def encode_exams(self, exams, keeps=None):
        return self.fuse_views(*self.encode_modalities(exams), keeps)

    def forward(self, images, keep=None):
        if isinstance(images, list):
            return self.encode_exams(images, keep)
        (full, subset) = self.encode_exams(
            [images], [keep] if keep is not None else None
        )
        return (full[0], subset[0])
