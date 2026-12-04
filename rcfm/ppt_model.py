import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.dinov2.modeling_dinov2 import Dinov2SelfAttention


class Dinov2SDPAAttention(Dinov2SelfAttention):

    def __init__(self, source):
        nn.Module.__init__(self)
        for name in (
            "num_attention_heads",
            "attention_head_size",
            "all_head_size",
            "query",
            "key",
            "value",
            "dropout",
        ):
            setattr(self, name, getattr(source, name))

    def forward(self, hidden_states, head_mask=None, output_attentions=False):
        if head_mask is not None or output_attentions:
            return super().forward(hidden_states, head_mask, output_attentions)
        q = self.transpose_for_scores(self.query(hidden_states))
        k = self.transpose_for_scores(self.key(hidden_states))
        v = self.transpose_for_scores(self.value(hidden_states))
        context = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout.p if self.training else 0.0
        )
        return (
            context.transpose(1, 2).reshape(
                *hidden_states.shape[:-1], self.all_head_size
            ),
        )


class DINOEncoderBase(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        from transformers import Dinov2Model
        from transformers import Dinov2Config

        c = cfg["model"]
        self.modalities = tuple(cfg["modalities"])
        self.chunk = cfg["slice_chunk"]
        if c.get("random_init", False):
            self.backbone = Dinov2Model(Dinov2Config(**c["backbone_config"]))
        elif c.get("test_backbone_config") is not None:
            self.backbone = Dinov2Model(Dinov2Config(**c["test_backbone_config"]))
        else:
            self.backbone = Dinov2Model.from_pretrained(
                c["backbone_path"], local_files_only=True, attn_implementation="eager"
            )
        for layer in self.backbone.encoder.layer:
            layer.attention.attention = Dinov2SDPAAttention(layer.attention.attention)
        self.backbone.requires_grad_(c.get("full_finetune", False))
        if not c.get("full_finetune", False):
            for layer in self.backbone.encoder.layer[
                -c.get("unfreeze_last_blocks", 2) :
            ]:
                layer.requires_grad_(True)
            self.backbone.layernorm.requires_grad_(True)
        if c.get("gradient_checkpointing", True):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def encode_slices(self, pixels):
        rgb = (pixels.expand(-1, 3, -1, -1) - self.image_mean) / self.image_std
        return self.backbone(pixel_values=rgb).last_hidden_state[:, 0].float()
