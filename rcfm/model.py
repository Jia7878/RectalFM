import math
import torch
from torch import nn
from .labels import REGRESSION, structure_heads


class FoundationModel(nn.Module):

    def __init__(self, cfg, with_text=False):
        super().__init__()
        from .fused_model import FusedDINOEncoder

        self.encoder = FusedDINOEncoder(cfg)
        self.chunk = cfg["slice_chunk"]
        dim = cfg["model"]["dim"]
        self.heads = nn.ModuleDict(
            {k: nn.Linear(dim, n) for (k, n) in structure_heads(cfg).items()}
        )
        self.regressors = nn.ModuleDict({k: nn.Linear(dim, 1) for k in REGRESSION})
        self.excluded_structure_labels = frozenset(
            cfg.get("structure_excluded_labels", [])
        )
        if not self.excluded_structure_labels.issubset(self.regressors):
            raise ValueError(
                "Only known regression labels can be excluded from structure supervision"
            )
        for key in self.excluded_structure_labels:
            self.regressors[key].requires_grad_(False)
        self.image_projection = nn.Linear(dim, 512, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.text_model = None
        self.tokenizer = None
        if with_text:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
            from peft import get_peft_model, LoraConfig

            c = cfg["text"]
            self.tokenizer = AutoTokenizer.from_pretrained(c["name"])
            if cfg["model"].get("random_init", False):
                base = AutoModel.from_config(AutoConfig.from_pretrained(c["name"]))
            else:
                base = AutoModel.from_pretrained(c["name"])
            self.text_model = get_peft_model(
                base,
                LoraConfig(
                    r=c["lora_rank"],
                    lora_alpha=c["lora_alpha"],
                    lora_dropout=c["lora_dropout"],
                    target_modules=["query", "value"],
                    bias="none",
                ),
            )
            self.text_projection = nn.Linear(base.config.hidden_size, 512, bias=False)
            self.max_length = c["max_length"]

    def forward(self, images, keep=None):
        return self.encoder(images, keep)

    def structured(self, z):
        return (
            {k: h(z) for (k, h) in self.heads.items()},
            {
                k: h(z).squeeze(-1)
                for (k, h) in self.regressors.items()
                if k not in self.excluded_structure_labels
            },
        )

    def encode_text(self, texts):
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        tokens = {k: v.to(self.logit_scale.device) for (k, v) in tokens.items()}
        output = self.text_model(**tokens).last_hidden_state
        weights = tokens["attention_mask"].unsqueeze(-1)
        pooled = (output * weights).sum(1) / weights.sum(1).clamp_min(1)
        return self.text_projection(pooled)
