"""
ConchAdapterLoRA: same as modelv8_backup_1_v7_noimg_luad_ver6.conch_adapter.ConchAdapter,
plus trainable LoRA adapters injected into CONCH's frozen ViT visual trunk.

Rationale (see PROTOTYPE_GROUNDING / conversation context): with CONCH fully
frozen, all LUAD-specific adaptation has to happen in the thin adapter heads
(prototype projections, learnable prompt context). WSSS-Tissue's ResNet38
backbone is fully fine-tuned end-to-end on LUAD images, which is the likely
reason it edges out the frozen-CONCH model specifically on the TE class.
LoRA gives the visual trunk a small number of trainable low-rank deltas in
its attention/MLP projections -- enough to adapt to LUAD-specific texture
without the cost/risk (catastrophic forgetting, overfitting on a small
dataset) of full fine-tuning.

This file does not modify modelv8_backup_1_v7_noimg_luad_ver6/conch_adapter.py
-- it only subclasses it.
"""
from modelv8_backup_1_v7_noimg_luad_ver6.conch_adapter import ConchAdapter

from src.lora import inject_lora_into_vit


class ConchAdapterLoRA(ConchAdapter):
    def __init__(self, *args, lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.0,
                 lora_target_modules=("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"),
                 lora_block_indices=None, **kwargs):
        super().__init__(*args, **kwargs)

        trunk = self.model.visual.trunk
        self.lora_modules = inject_lora_into_vit(
            trunk,
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            target_modules=lora_target_modules,
            block_indices=lora_block_indices,
        )
        for m in self.lora_modules:
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)

        n_lora_params = sum(p.numel() for m in self.lora_modules for p in (m.lora_A, m.lora_B))
        print(f"[ConchAdapterLoRA] injected LoRA into {len(self.lora_modules)} linear layers "
              f"in the CONCH visual trunk ({n_lora_params:,} trainable LoRA params, "
              f"r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout})")

    def lora_parameters(self):
        params = []
        for m in self.lora_modules:
            params += [m.lora_A, m.lora_B]
        return params
