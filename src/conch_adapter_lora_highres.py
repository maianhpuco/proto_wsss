"""
ConchAdapterLoRAHighRes: same as src.conch_adapter_lora.ConchAdapterLoRA, plus
upsampling every image to a higher input resolution (default 448x448) before
it reaches the CONCH visual trunk.

Rationale: LUAD-HistoSeg patches are natively 224x224, but CONCH's
"conch_ViT-B-16" was pretrained at 448x448 (model_configs/conch_ViT-B-16.json
-> vision_cfg.image_size = 448, patch_size = 16 -> a native 28x28 token
grid). Feeding 224x224 patches only produces a 14x14 token grid -- 4x fewer
spatial positions for the FPN (modelv8_backup_1_v7_noimg_luad_ver6.model's
SegFormerFeaturePyramid) to upsample from.

CONCH's trunk is built with dynamic_img_size=True (timm ViT), so it already
resamples its positional embedding to whatever grid size the input produces
-- no manual interpolate_pos_embed() is needed. Upsampling to 448x448 is in
fact better than the textbook 224->448 case: 448 is CONCH's *native* size, so
the positional embedding needs no resampling at all (exact grid match),
unlike at 224x224 where it's already being downsampled on every forward pass.

This file does not modify src/conch_adapter_lora.py -- it only subclasses it.
"""
import torch.nn.functional as F

from src.conch_adapter_lora import ConchAdapterLoRA


class ConchAdapterLoRAHighRes(ConchAdapterLoRA):
    def __init__(self, *args, input_size: int = 448, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_size = input_size

    def _upsample(self, images):
        if images.shape[-2] == self.input_size and images.shape[-1] == self.input_size:
            return images
        return F.interpolate(images, size=(self.input_size, self.input_size),
                              mode="bilinear", align_corners=False)

    def encode_image(self, images, normalize: bool = True):
        return super().encode_image(self._upsample(images), normalize=normalize)

    def visual_intermediates(self, images):
        return super().visual_intermediates(self._upsample(images))

    def visual_intermediates_raw(self, images):
        return super().visual_intermediates_raw(self._upsample(images))
