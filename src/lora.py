"""
Generic LoRA (Low-Rank Adaptation) injection for timm-style Vision
Transformer blocks -- used to partially unfreeze CONCH's visual trunk
without full fine-tuning.

CONCH's visual encoder (`model.visual.trunk`) is a standard timm
VisionTransformer: a `nn.ModuleList` of blocks, each with
`block.attn.qkv` / `block.attn.proj` (attention) and
`block.mlp.fc1` / `block.mlp.fc2` (MLP) `nn.Linear` layers. LoRALinear
wraps one such frozen Linear with a trainable low-rank delta and is a
drop-in replacement (same forward signature), so injection is just
swapping the submodule in place -- no changes needed to timm's own
forward() code.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear: y = W0 x + b0 + (alpha/r) * (x @ A^T @ B^T)."""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        self.r = r
        self.scale = alpha / r

        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)  # delta starts at exactly 0 -> identical to base model at init

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        base_out = self.base(x)
        lora_out = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + self.scale * lora_out


def inject_lora_into_vit(trunk, r=8, alpha=16, dropout=0.0,
                          target_modules=("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"),
                          block_indices=None):
    """
    Replace target nn.Linear submodules inside `trunk.blocks[i]` with
    LoRALinear wrappers, in place.

    Args:
        trunk: a timm VisionTransformer (must have `.blocks`)
        r, alpha, dropout: LoRA hyperparameters
        target_modules: dotted attribute paths (relative to each block) to wrap
        block_indices: which block indices to inject into (None = all blocks)

    Returns:
        list of the newly-created LoRALinear modules (for easy param collection)
    """
    if not hasattr(trunk, "blocks"):
        raise ValueError("trunk has no `.blocks` -- expected a timm-style VisionTransformer")

    blocks = trunk.blocks
    indices = range(len(blocks)) if block_indices is None else block_indices
    injected = []

    for i in indices:
        block = blocks[i]
        for path in target_modules:
            *parent_attrs, leaf_attr = path.split(".")
            parent = block
            ok = True
            for attr in parent_attrs:
                if not hasattr(parent, attr):
                    ok = False
                    break
                parent = getattr(parent, attr)
            if not ok or not hasattr(parent, leaf_attr):
                continue
            leaf = getattr(parent, leaf_attr)
            if not isinstance(leaf, nn.Linear):
                continue
            lora_linear = LoRALinear(leaf, r=r, alpha=alpha, dropout=dropout)
            setattr(parent, leaf_attr, lora_linear)
            injected.append(lora_linear)

    return injected


def lora_parameters(injected_modules):
    """Flat list of trainable LoRA parameters (lora_A, lora_B) for the optimizer."""
    params = []
    for m in injected_modules:
        params += [m.lora_A, m.lora_B]
    return params
