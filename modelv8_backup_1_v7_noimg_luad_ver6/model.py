import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

from model.segform import mix_transformer
from model.conch_adapter import ConchAdapter

class AdaptiveLayer(nn.Module):
    def __init__(self, in_dim, n_ratio, out_dim):
        super().__init__()
        hidden_dim = int(in_dim * n_ratio)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.relu = nn.ReLU()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# class SwinTransformerBlockV2(nn.Module):
#     """
#     Lightweight Swin Transformer V2 block for spatial aggregation.

#     Input  : x of shape [B, H*W, C]
#     Output : same shape [B, H*W, C]
#     """

#     def __init__(self, dim, num_heads=8, window_size=7, shift_size=0):
#         super().__init__()
#         self.dim = dim
#         self.num_heads = num_heads
#         self.window_size = window_size
#         self.shift_size = shift_size

#         self.norm1 = nn.LayerNorm(dim)
#         self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
#         self.norm2 = nn.LayerNorm(dim)
#         self.mlp = nn.Sequential(
#             nn.Linear(dim, dim * 4),
#             nn.GELU(),
#             nn.Linear(dim * 4, dim),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             x: [B, H*W, C]
#         Returns:
#             x: [B, H*W, C]
#         """
#         B, L, C = x.shape
#         H = W = int(L ** 0.5)  # assume square maps

#         # Optional cyclic shift
#         if self.shift_size > 0:
#             x_2d = x.view(B, H, W, C)
#             x_2d = torch.roll(x_2d, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
#             x = x_2d.view(B, H * W, C)

#         # Partition into non‑overlapping windows and apply MHSA inside each window
#         x_windows = self.window_partition(x.view(B, H, W, C), self.window_size)  # [B*n_win, Ws*Ws, C]
#         attn_windows, _ = self.attn(x_windows, x_windows, x_windows)

#         # Reverse windows back to full feature map
#         x = self.window_reverse(attn_windows, self.window_size, H, W)  # [B, H*W, C]

#         # Reverse cyclic shift
#         if self.shift_size > 0:
#             x_2d = x.view(B, H, W, C)
#             x_2d = torch.roll(x_2d, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
#             x = x_2d.view(B, H * W, C)

#         # Standard Transformer-style residual + MLP
#         x = x + self.norm1(x)
#         x = x + self.mlp(self.norm2(x))
#         return x

#     @staticmethod
#     def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
#         """
#         Args:
#             x: [B, H, W, C]
#         Returns:
#             windows: [B*n_windows, window_size*window_size, C]
#         """
#         B, H, W, C = x.shape
#         x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
#         # [B, num_h, num_w, Ws, Ws, C] → [B*num_h*num_w, Ws*Ws, C]
#         windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
#         windows = windows.view(-1, window_size * window_size, C)
#         return windows

#     @staticmethod
#     def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
#         """
#         Args:
#             windows: [B*n_windows, window_size*window_size, C]
#         Returns:
#             x: [B, H*W, C]
#         """
#         B = int(windows.shape[0] / (H * W / window_size / window_size))
#         x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
#         x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # [B, num_h, Ws, num_w, Ws, C]
#         x = x.view(B, H * W, -1)
#         return x


# class SpatialAggregation(nn.Module):
#     """
#     Spatial Aggregation module (PartCATSeg-style) to refine CAMs.

#     We treat each prototype channel as a "token" (like a text token in the paper).

#     Inputs:
#         cost_volume   : [B, P, H, W]  - raw CAM / similarity map over P prototypes
#         image_features: [B, C_img, H, W] - image features at the same spatial resolution

#     Output:
#         refined_cost  : [B, P, H, W]  - refined CAM with spatial context aggregated
#     """

#     def __init__(
#         self,
#         dim: int = 256,
#         depth: int = 2,
#         num_heads: int = 8,
#         window_size: int = 7,
#         in_channels: int = 512,
#     ):
#         super().__init__()
#         self.dim = dim

#         # Project image features to internal dimension used by the Swin blocks
#         # e.g., [B, 512, H, W] → [B, 256, H, W]
#         self.proj = nn.Conv2d(in_channels, dim, kernel_size=1)

#         # Stack of Swin blocks: alternating non‑shifted and shifted windows
#         self.layers = nn.ModuleList()
#         for i in range(depth):
#             shift_size = 0 if (i % 2 == 0) else window_size // 2
#             self.layers.append(
#                 SwinTransformerBlockV2(
#                     dim=dim,
#                     num_heads=num_heads,
#                     window_size=window_size,
#                     shift_size=shift_size,
#                 )
#             )

#         self.norm = nn.LayerNorm(dim)

#     def forward(self, cost_volume: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             cost_volume   : [B, P, H, W]  - raw CAMs / prototype similarities
#             image_features: [B, C_img, H, W] - backbone features (same H,W)

#         Returns:
#             refined_cost  : [B, P, H, W]
#         """
#         B, P, H, W = cost_volume.shape

#         # 1) Project image features to internal dim and flatten spatially
#         x = self.proj(image_features)            # [B, dim, H, W]
#         x = x.flatten(2).transpose(1, 2)         # [B, H*W, dim]

#         # 2) Refine each prototype channel independently, using shared Swin blocks
#         refined_cost = []
#         for p in range(P):
#             # cost_p: [B, H, W] → [B, H*W, 1]
#             cost_p = cost_volume[:, p]                    # [B, H, W]
#             cost_p = cost_p.flatten(1).unsqueeze(-1)      # [B, H*W, 1]

#             # Fuse cost with image features.
#             # We follow the paper's spirit: use cost as a per‑location scale of image features.
#             fused = x + cost_p * x                        # [B, H*W, dim]
#             fused = self.norm(fused)

#             # Apply the Swin Transformer stack
#             for layer in self.layers:
#                 fused = layer(fused)                      # [B, H*W, dim]

#             # Collapse feature dimension to get a refined scalar cost per location
#             refined_p = fused.mean(dim=-1)                # [B, H*W]
#             refined_cost.append(refined_p)

#         # Stack back to [B, P, H, W]
#         refined_cost = torch.stack(refined_cost, dim=1)   # [B, P, H*W]
#         refined_cost = refined_cost.view(B, P, H, W)
#         return refined_cost


class SegFormerFeaturePyramid(nn.Module):
    """
    SegFormer-style Feature Pyramid Module.
    Creates a multi-scale feature pyramid with specific resolutions and channel dimensions.
    
    Input: List of 4 feature maps [F1, F2, F3, F4] at different resolutions
    Output: 4 pyramid levels:
        - P1: [B, 256, 28, 28]
        - P2: [B, 128, 56, 56]
        - P3: [B, 64, 112, 112]
        - P4: [B, 32, 224, 224]
    """
    def __init__(self, in_channels=512, target_sizes=[(28, 28), (56, 56), (112, 112), (224, 224)], 
                 target_channels=[256, 128, 64, 32]):
        super().__init__()
        self.target_sizes = target_sizes
        self.target_channels = target_channels
        
        # Projection layers for each pyramid level
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, ch, kernel_size=1, bias=False),
                nn.GroupNorm(16, ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(16, ch),
                nn.SiLU(inplace=True),
            )
            for ch in target_channels
        ])
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features):
        """
        Args:
            features: List of 4 feature maps [F1, F2, F3, F4]
                     Each can be [B, C, H, W] at different resolutions
        Returns:
            pyramid: List of 4 feature maps [P1, P2, P3, P4]
                    P1: [B, 256, 28, 28]
                    P2: [B, 128, 56, 56]
                    P3: [B, 64, 112, 112]
                    P4: [B, 32, 224, 224]
        """
        pyramid = []
        for i, (target_size, proj_layer) in enumerate(zip(self.target_sizes, self.projections)):
            # Use feature from corresponding level (F1->P1, F2->P2, etc.)
            # Or use the deepest feature (F4) for all levels if needed
            feat = features[min(i, len(features) - 1)]  # Use F4 for all if i >= len(features)
            
            # Project to target channel dimension
            feat = proj_layer(feat)  # [B, target_ch, H_orig, W_orig]
            
            # Upsample/downsample to target resolution
            feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            
            pyramid.append(feat)
        
        return pyramid


class LightweightFPNDecoder(nn.Module):
    """
    2025 SOTA shared decoder for frozen CONCH intermediate features.
    Input : [B, 768, H, W]  →  Output: [B, 512, H, W] (refined + boundary-aware)
    Used on ALL 4 intermediate layers (F1–F4).
    """
    def __init__(self, in_channels=768, out_channels=512, depth=8, base_ch=256, dropout=0.1):
        super().__init__()
        self.depth = depth
        
        # 1. Initial projection 768 → base_ch
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=1, bias=False),
            nn.GroupNorm(16, base_ch),
            nn.SiLU(inplace=True)
        )
        
        # 2. Shared residual blocks (depth=8 is the 2025 sweet spot)
        blocks = []
        for i in range(depth):
            blocks.append(nn.Sequential(
                nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(16, base_ch),
                nn.SiLU(inplace=True),
                nn.Dropout2d(dropout),
                nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(16, base_ch),
            ))
        self.blocks = nn.ModuleList(blocks)
        
        # 1×1 skip connections (one per block)
        self.skips = nn.ModuleList([
            nn.Conv2d(base_ch, base_ch, kernel_size=1) for _ in range(depth)
        ])
        
        # 3. Final projection to out_channels (512)
        self.final = nn.Sequential(
            nn.Conv2d(base_ch, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(16, out_channels),
        )
        
        # Initialize
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Use 'relu' instead of 'silu' for compatibility with older PyTorch versions
                # The actual activation is still SiLU in forward(), this is just for initialization
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: [B, 768, H, W]
        x = self.proj(x)                    # → [B, 256, H, W]
        for block, skip in zip(self.blocks, self.skips):
            identity = skip(x)
            x = block(x)
            x = x + identity                # residual
            x = F.silu(x)
        x = self.final(x)                   # → [B, 512, H, W]
        x = F.normalize(x, dim=1)           # CRITICAL for cosine similarity
        return x


class ClsNetwork(nn.Module):
    def __init__(
        self,
        backbone='mit_b1',
        cls_num_classes=4,
        clip_adapter: Optional[ConchAdapter] = None,
        stride=[4, 2, 2, 1],
        pretrained=True,
        enable_text_fusion=False,
        text_prompts=None,
        fusion_dim=None,
        spatial_agg_all_scales: bool = False,
        num_learnable_per_class: Optional[int] = None,
    ): 
        super().__init__()
        self.cls_num_classes = cls_num_classes
        self.clip_adapter = clip_adapter
        self.stride = stride
        self.cam_fusion_levels = (1, 2, 3)
        # Whether to apply spatial aggregation to all CAM scales (cam1‑4) or only cam4.
        # main7 uses the default (False, only cam4); main8 can enable True via config.
        self.spatial_agg_all_scales = spatial_agg_all_scales

        if self.clip_adapter is None:
            raise ValueError("clip_adapter is required")

        # TEXT PROMPTS = PROTOTYPES
        with torch.no_grad():
            all_text_feats, class_text_feats = self.clip_adapter.encode_text(normalize=True)

        self.num_prototypes_per_class = [
            len(prompts) for prompts in self.clip_adapter.prompt_learner.prompts_per_class
        ]   # e.g. [3, 3, 3, 3] or [10, 10, 10, 10]

        self.total_prototypes = all_text_feats.shape[0]  # e.g. 12 or 40
        self.prototype_feature_dim = all_text_feats.shape[1]  # 768 from CONCH
        print("> prototype_feature_dim", self.prototype_feature_dim)

        # Text prototypes: (N_text, 768) from text prompts
        self.register_buffer("prototypes", all_text_feats)           # (N_text, 768)
        self.register_buffer("class_prototypes", class_text_feats)   # (num_classes, 768)
        
        # Project text prototypes to 512 dim to match learnable image prototypes
        self.text_prototype_dim = 512
        self.text_proj = nn.Linear(self.prototype_feature_dim, self.text_prototype_dim)
        nn.init.xavier_uniform_(self.text_proj.weight)
        nn.init.zeros_(self.text_proj.bias)
        
        # Determine number of learnable prototypes per class
        # If num_learnable_per_class is None, match text count (backward compatible)
        if num_learnable_per_class is not None:
            self.num_learnable_per_class_list = [num_learnable_per_class] * cls_num_classes
        else:
            self.num_learnable_per_class_list = list(self.num_prototypes_per_class)  # match text
        self.total_learnable_prototypes = sum(self.num_learnable_per_class_list)
        
        print(f"> text prototypes per class: {self.num_prototypes_per_class}")
        print(f"> learnable prototypes per class: {self.num_learnable_per_class_list}")
        print(f"> total text: {self.total_prototypes}, total learnable: {self.total_learnable_prototypes}")
        
        # Learnable image prototypes: (total_learnable, 512)
        # Initialize with small random values
        self.learnable_image_prototypes = nn.Parameter(
            torch.randn(self.total_learnable_prototypes, self.text_prototype_dim) * 0.02,
            requires_grad=True
        )
        
        # Track if learnable prototypes should be frozen (for warmup)
        self.learnable_prototypes_frozen = False
        
        # Total prototypes per class: text_per_class + learnable_per_class
        # e.g. 3+3=6, or 10+10=20, or 3+2=5
        self.total_prototypes_combined = self.total_prototypes + self.total_learnable_prototypes
        
        # k_list: number of combined prototypes per class
        self.k_list = torch.tensor([
            t + l for t, l in zip(self.num_prototypes_per_class, self.num_learnable_per_class_list)
        ])  # e.g. [6,6,6,6] or [20,20,20,20] or [5,5,5,5]
        
        # Global Contrastive Regularization module
        # Projects global image features for better alignment with prototypes
        # Initialized to identity (like CONCH zero-shot)
        self.global_img_proj = nn.Linear(self.text_prototype_dim, self.text_prototype_dim, bias=False)
        # Initialize as identity matrix so it starts as identity mapping
        nn.init.eye_(self.global_img_proj.weight)
        
        # Learnable temperature for contrastive loss (typical range: 0.07-0.2)
        # Increased to 0.1 for better stability
        self.contrastive_temperature = nn.Parameter(torch.tensor(0.1))
        
        # Number of prototypes per class (e.g. 6: 3 text + 3 learnable, or 5: 3 text + 2 learnable)
        # For contrastive loss, we only use learnable prototypes
        self.proto_per_class = self.k_list[0].item()  # combined prototypes per class
        self.learnable_proto_per_class = self.num_learnable_per_class_list[0]  # learnable prototypes per class
        print(f"> proto_per_class (combined): {self.proto_per_class}, learnable_proto_per_class: {self.learnable_proto_per_class}")

        # Backbone
        self.use_clip_visual = backbone.startswith("conch")
        if self.use_clip_visual:
            trunk = getattr(getattr(self.clip_adapter.model, "visual", None), "trunk", None)
            visual_width = getattr(trunk, "embed_dim", self.prototype_feature_dim)
            self.in_channels = [visual_width] * 4
        else:
            self.encoder = getattr(mix_transformer, backbone)(stride=self.stride)
            self.in_channels = self.encoder.embed_dims
            if pretrained:
                state_dict = torch.load('./pretrained/'+backbone+'.pth', map_location="cpu")
                state_dict = {k: v for k, v in state_dict.items() if "head" not in k}
                self.encoder.load_state_dict(state_dict, strict=False)
                
        # Logit scales
        self.logit_scale1 = nn.Parameter(torch.ones([]) * (1 / 0.07))
        self.logit_scale2 = nn.Parameter(torch.ones([]) * (1 / 0.07))
        self.logit_scale3 = nn.Parameter(torch.ones([]) * (1 / 0.07))
        self.logit_scale4 = nn.Parameter(torch.ones([]) * (1 / 0.07))

        # Image feature projectors: NOT NEEDED - visual_intermediates already projects to 512-dim
        # The features from visual_intermediates are already 512-dim via visual_proj in conch_adapter
        # So we can use them directly without additional projection
        
        # Shared lightweight FPN decoder to refine raw CONCH features (768-dim → 512-dim)
        # Applied to all 4 intermediate layers (F1-F4 → R1-R4)
        self.shared_decoder = LightweightFPNDecoder(
            in_channels=768,      # Raw CONCH feature dimension
            out_channels=512,     # Target dimension (matches prototype dim)
            depth=8,              # Number of residual blocks
            base_ch=256,          # Internal channel dimension
            dropout=0.1
        )
        
        # SegFormer-style Feature Pyramid
        # Creates pyramid with resolutions: 28x28, 56x56, 112x112, 224x224
        # and channels: 256, 128, 64, 32
        self.feature_pyramid = SegFormerFeaturePyramid(
            in_channels=512,  # Input from refined features R1-R4
            target_sizes=[(28, 28), (56, 56), (112, 112), (224, 224)],
            target_channels=[256, 128, 64, 32]
        )
        
        # Prototype projection layers for each pyramid level
        # Project prototypes from 512-dim to match each pyramid level's channel dimension
        self.proto_projections = nn.ModuleList([
            nn.Linear(self.text_prototype_dim, ch, bias=False)  # 512 -> 256, 128, 64, 32
            for ch in [256, 128, 64, 32]
        ])
        # Initialize prototype projections
        for proj in self.proto_projections:
            nn.init.xavier_uniform_(proj.weight)
        
        # Spatial aggregation module (PartCATSeg-style) to refine CAMs.
        # We reuse the same module across scales; only the channel dimension of the
        # feature maps matters (with CONCH this is 512 after decoder refinement).
        # If you later change the backbone, adjust `in_channels` accordingly.
        # self.spatial_agg = SpatialAggregation(
        #     dim=256,                 # internal feature dim inside Swin blocks
        #     depth=2,                 # number of Swin blocks
        #     num_heads=8,
        #     window_size=7,
        #     in_channels=self.text_prototype_dim,  # image features are 512‑dim after decoder
        # )
        
        # Text fusion (optional)
        
        self.text_fusion = None 
           

    def get_param_groups(self):
        regularized = []
        not_regularized = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            # we do not regularize biases nor Norm parameters
            if name.endswith(".bias") or len(param.shape) == 1:
                not_regularized.append(param)
            else:
                regularized.append(param)
        return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]

    def init_prototypes_from_text(self, device):
        if self.prototype_initialized or self.prototype_init_mode == "random":
            return None
        if self.text_fusion is None:
            return None
        with torch.no_grad():
            text_feats = self.text_fusion.text_encoder(device)  # [C, D]
            base = text_feats[:, None, :].repeat(1, self.num_prototypes_per_class, 1)
            base = base.view(self.total_prototypes, -1)
            if self.prototype_text_noise_std > 0:
                noise = torch.randn_like(base) * self.prototype_text_noise_std
                base = base + noise
            self.prototypes.data = base.to(device)
            if self.prototype_init_mode == "text_fixed":
                self.prototypes.requires_grad_(False)
            self.prototype_initialized = True
        return text_feats
    
    def freeze_learnable_prototypes(self):
        """Freeze learnable image prototypes (for warmup phase)"""
        self.learnable_image_prototypes.requires_grad_(False)
        self.learnable_prototypes_frozen = True
        
    def unfreeze_learnable_prototypes(self):
        """Unfreeze learnable image prototypes (after warmup phase)"""
        self.learnable_image_prototypes.requires_grad_(True)
        self.learnable_prototypes_frozen = False
    
    def compute_contrastive_loss(self, global_img_feat, learnable_prototypes, labels):
        """
        Compute Global Contrastive Regularization loss with proper multi-label handling.
        ONLY uses learnable image prototypes (not text prototypes).
        
        Args:
            global_img_feat: [B, 512] - Global image embedding from CONCH
            learnable_prototypes: [N_learnable, 512] - Only learnable image prototypes
            labels: [B, num_classes] - Multi-label binary tensor (e.g., [B, 4])
        
        Returns:
            contrastive_loss: scalar tensor
        """
        B = global_img_feat.shape[0]
        
        # Project global image features (initialized to identity)
        projected_img_feat = self.global_img_proj(global_img_feat)  # [B, 512]
        
        # Normalize both image features and prototypes
        projected_img_feat = F.normalize(projected_img_feat, dim=-1)  # [B, 512]
        learnable_prototypes_norm = F.normalize(learnable_prototypes, dim=-1)  # [N_learnable, 512]
        
        # Compute cosine similarity: [B, N_learnable] (only learnable prototypes)
        sim = (projected_img_feat @ learnable_prototypes_norm.t()) / self.contrastive_temperature
        
        # Properly handle multi-label classification
        # Create target matrix: [B, N_learnable] where 1 indicates positive prototype, 0 negative
        targets = torch.zeros(B, self.total_learnable_prototypes, device=labels.device)
        
        learn_offset = 0
        for class_idx in range(self.cls_num_classes):
            # Get samples that have this class as positive
            class_mask = labels[:, class_idx] > 0.5  # [B] - boolean mask
            n_learn = self.num_learnable_per_class_list[class_idx]
            
            if class_mask.any():
                # Mark learnable prototypes for this class as positive
                targets[class_mask, learn_offset:learn_offset + n_learn] = 1.0
            learn_offset += n_learn
        
        # Use binary cross-entropy with logits for multi-label loss
        # This properly handles cases where multiple classes (and thus multiple prototype groups) are positive
        contrastive_loss = F.binary_cross_entropy_with_logits(sim, targets, reduction='mean')
        
        return contrastive_loss
    
    def forward(self, x, labels=None):
        # CRITICAL FIX: Recompute prototypes from learnable prompts each forward pass
        # This ensures gradients flow through the learnable prompt context vectors
        with torch.set_grad_enabled(self.training):  # Enable grad if training
            all_text_feats, class_text_feats = self.clip_adapter.encode_text(normalize=True)
        
        # Project text prototypes from 768 to 512 dim
        text_prototypes_proj = self.text_proj(all_text_feats)  # (N_text, 512)
        text_prototypes_proj = F.normalize(text_prototypes_proj, dim=-1)
        
        # Get learnable image prototypes (N_learnable, 512)
        learnable_prototypes = F.normalize(self.learnable_image_prototypes, dim=-1)
        
        # Concatenate text and learnable prototypes per class (grouped, not interleaved)
        # Order: [text_cls0_0, ..., text_cls0_T, learn_cls0_0, ..., learn_cls0_L,
        #         text_cls1_0, ..., text_cls1_T, learn_cls1_0, ..., learn_cls1_L, ...]
        # This gives (T + L) prototypes per class
        combined_parts = []
        text_offset = 0
        learn_offset = 0
        for c in range(self.cls_num_classes):
            n_text = self.num_prototypes_per_class[c]
            n_learn = self.num_learnable_per_class_list[c]
            combined_parts.append(text_prototypes_proj[text_offset:text_offset + n_text])
            combined_parts.append(learnable_prototypes[learn_offset:learn_offset + n_learn])
            text_offset += n_text
            learn_offset += n_learn
        combined_prototypes = torch.cat(combined_parts, dim=0)  # (total_combined, 512)
        
        projected_prototypes = F.normalize(combined_prototypes, dim=-1)  # (total_combined, 512)

        if self.use_clip_visual:
            # Extract 4 raw intermediate feature maps from CONCH (768-dim, before projection)
            feats_768 = self.clip_adapter.visual_intermediates_raw(x)
            while len(feats_768) < 4:
                feats_768.append(F.avg_pool2d(feats_768[-1], 2, 2))
            
            # Name the 4 raw intermediate feature maps: F1, F2, F3, F4 (768-dim)
            F1 = feats_768[0]  # [B, 768, H1, W1]
            F2 = feats_768[1]  # [B, 768, H2, W2]
            F3 = feats_768[2]  # [B, 768, H3, W3]
            F4 = feats_768[3]  # [B, 768, H4, W4]
            
            # Apply shared decoder to refine F1-F4 → R1-R4 (768-dim → 512-dim)
            R1 = self.shared_decoder(F1)  # [B, 512, H1, W1]
            R2 = self.shared_decoder(F2)  # [B, 512, H2, W2]
            R3 = self.shared_decoder(F3)  # [B, 512, H3, W3]
            R4 = self.shared_decoder(F4)  # [B, 512, H4, W4]
            
            # Cache R4 for CONCH-native fg/bg feature extraction (ver6)
            # R4 is in CONCH feature space (512-dim, L2-normalized per pixel)
            # and can be used for masked average pooling instead of re-encoding images
            self._cached_R4 = R4
            
            # Create SegFormer-style feature pyramid from refined features
            # Input: [R1, R2, R3, R4] at various resolutions
            # Output: [P1, P2, P3, P4] with fixed resolutions and channels
            # P1: [B, 256, 28, 28], P2: [B, 128, 56, 56], P3: [B, 64, 112, 112], P4: [B, 32, 224, 224]
            pyramid_features = self.feature_pyramid([R1, R2, R3, R4])
            P1, P2, P3, P4 = pyramid_features
            
            # Extract global image embedding (CLS token) from CONCH
            # encode_image already returns [B, 512] - no projection needed
            global_image_feat = self.clip_adapter.encode_image(x, normalize=True)  # [B, 512]
            # Store global image feature for later use
            self.global_image_feature = global_image_feat
        else:
            _x_all, _ = self.encoder(x)
            F1, F2, F3, F4 = _x_all[0], _x_all[1], _x_all[2], _x_all[3]
            # For non-CONCH backbones, apply decoder if needed or use features directly
            # If features are not 512-dim, we may need to project them first
            # For now, assume they're already in a usable format
            R1, R2, R3, R4 = F1, F2, F3, F4
            # Create SegFormer-style feature pyramid from features
            pyramid_features = self.feature_pyramid([R1, R2, R3, R4])
            P1, P2, P3, P4 = pyramid_features
            # For non-CONCH backbones, set global_image_feature to None or use a placeholder
            self.global_image_feature = None

        # Project prototypes to match each pyramid level's channel dimension
        # projected_prototypes: [24, 512] -> project to [24, 256], [24, 128], [24, 64], [24, 32]
        proto_p1 = self.proto_projections[0](projected_prototypes)  # [24, 256]
        proto_p2 = self.proto_projections[1](projected_prototypes)  # [24, 128]
        proto_p3 = self.proto_projections[2](projected_prototypes)  # [24, 64]
        proto_p4 = self.proto_projections[3](projected_prototypes)  # [24, 32]
        
        # Normalize projected prototypes
        proto_p1 = F.normalize(proto_p1, dim=-1)
        proto_p2 = F.normalize(proto_p2, dim=-1)
        proto_p3 = F.normalize(proto_p3, dim=-1)
        proto_p4 = F.normalize(proto_p4, dim=-1)
        
        # Flatten spatial dimensions for CAM computation (use pyramid features P1-P4)
        # P1: [B, 256, 28, 28], P2: [B, 128, 56, 56], P3: [B, 64, 112, 112], P4: [B, 32, 224, 224]
        P1_flat = P1.permute(0, 2, 3, 1).reshape(x.size(0), -1, P1.shape[1])  # [B, 28*28, 256]
        P2_flat = P2.permute(0, 2, 3, 1).reshape(x.size(0), -1, P2.shape[1])  # [B, 56*56, 128]
        P3_flat = P3.permute(0, 2, 3, 1).reshape(x.size(0), -1, P3.shape[1])  # [B, 112*112, 64]
        P4_flat = P4.permute(0, 2, 3, 1).reshape(x.size(0), -1, P4.shape[1])  # [B, 224*224, 32]
        
        def compute_cam_pyramid(feat_map, proto_proj, logit_scale, target_size):
            """
            Compute raw CAM for a given pyramid level.
            
            Args:
                feat_map  : [B, N, C]  - flattened pyramid features (N = H*W, C = pyramid channel)
                proto_proj: [24, C]    - prototypes projected to pyramid channel dimension
                logit_scale: scalar nn.Parameter
                target_size: (H, W) tuple for reshaping
            Returns:
                cam      : [B, 24, H, W] - raw prototype‑wise similarity map
            """
            B, N, C = feat_map.shape
            H, W = target_size
            feat_norm = F.normalize(feat_map, dim=-1)             # [B, N, C]
            proto_norm = F.normalize(proto_proj, dim=-1)          # [24, C]
            # Use logit_scale so its gradients are propagated
            sim = logit_scale * (feat_norm @ proto_norm.t())      # [B, N, 24]
            cam = sim.permute(0, 2, 1).view(B, self.total_prototypes_combined, H, W)
            return cam

        # Compute raw CAMs at all 4 pyramid levels
        cam1 = compute_cam_pyramid(P1_flat, proto_p1, self.logit_scale1, (28, 28))   # [B, 24, 28, 28]
        cam2 = compute_cam_pyramid(P2_flat, proto_p2, self.logit_scale2, (56, 56))   # [B, 24, 56, 56]
        cam3 = compute_cam_pyramid(P3_flat, proto_p3, self.logit_scale3, (112, 112)) # [B, 24, 112, 112]
        cam4 = compute_cam_pyramid(P4_flat, proto_p4, self.logit_scale4, (224, 224)) # [B, 24, 224, 224]

        # -------------------------------------------------------------
        # Spatial Aggregation on CAMs (PartCATSeg idea) - COMMENTED OUT
        # -------------------------------------------------------------
        # By default, we refine only the deepest CAM (cam4) using image features at
        # the same scale. For experiments (e.g., main8) we can also refine all
        # scales (cam1‑4) by setting spatial_agg_all_scales=True.
        # Interpretation:
        #   - cost_volume    = raw CAM over prototypes: [B, P, Hi, Wi]
        #   - image_features = backbone feature map   : [B, C_img, Hi, Wi]
        #
        # raw_cost    = softmax(cost_volume, dim=1)          # per‑pixel distribution over P prototypes
        # refined_cam = spatial_agg(raw_cost, image_features)
        # -------------------------------------------------------------
        # if self.spatial_agg_all_scales:
        #     # Refine all four CAM scales with their corresponding image features
        #     raw_cost1 = F.softmax(cam1, dim=1)
        #     raw_cost2 = F.softmax(cam2, dim=1)
        #     raw_cost3 = F.softmax(cam3, dim=1)
        #     raw_cost4 = F.softmax(cam4, dim=1)
        #
        #     cam1 = self.spatial_agg(raw_cost1, R1)  # [B, 24, H1, W1]
        #     cam2 = self.spatial_agg(raw_cost2, R2)  # [B, 24, H2, W2]
        #     cam3 = self.spatial_agg(raw_cost3, R3)  # [B, 24, H3, W3]
        #     cam4 = self.spatial_agg(raw_cost4, R4)  # [B, 24, H4, W4]
        # else:
        #     # Refine only the deepest scale (cam4) – this is the default used by main7
        #     raw_cost4 = F.softmax(cam4, dim=1)             # [B, 24, H4, W4]
        #     image_features_last = R4                      # [B, C_img=512, H4, W4]
        #     cam4 = self.spatial_agg(raw_cost4, image_features_last)

        # CRITICAL FIX: Compute cls1-4 from their respective CAMs to allow gradients to flow
        # through all logit_scale parameters. Using raw CAMs (no spatial aggregation refinement).
        # Note: Now we have 24 prototypes total (6 per class)
        cls1 = F.adaptive_avg_pool2d(cam1, 1).view(x.size(0), self.total_prototypes_combined)
        cls2 = F.adaptive_avg_pool2d(cam2, 1).view(x.size(0), self.total_prototypes_combined)
        cls3 = F.adaptive_avg_pool2d(cam3, 1).view(x.size(0), self.total_prototypes_combined)
        cls4 = F.adaptive_avg_pool2d(cam4, 1).view(x.size(0), self.total_prototypes_combined)
        
        # Keep cam4 with gradients for contrastive loss and CAM regularization
        # cam1-3 can be detached if not used elsewhere, but cls1-3 now have gradients from their CAMs

        feature_map_for_diversity = P4  # Use deepest pyramid level P4 [B, 32, 224, 224]
        cam_weights = None
        text_features_out = (self.prototypes, self.class_prototypes)  # ← Both!

        if self.text_fusion is not None:
            # cam_fusion_levels = (1, 2, 3) corresponds to R2, R3, R4 (refined features)
            pooled_feats = [
                F.adaptive_avg_pool2d(R2, 1).flatten(1),
                F.adaptive_avg_pool2d(R3, 1).flatten(1),
                F.adaptive_avg_pool2d(R4, 1).flatten(1)
            ]
            proto_levels = [projected_prototypes] * 3
            cam_weights, _ = self.text_fusion(pooled_feats, proto_levels, return_text=True)
        
        # Compute Global Contrastive Regularization loss if labels are provided
        # ONLY uses learnable image prototypes (not text prototypes)
        contrastive_loss = None
        if labels is not None and self.training:
            # global_image_feat is already extracted and stored in self.global_image_feature
            if hasattr(self, 'global_image_feature') and self.global_image_feature is not None:
                # Use only learnable prototypes instead of combined prototypes
                contrastive_loss = self.compute_contrastive_loss(
                    self.global_image_feature,  # [B, 512]
                    learnable_prototypes,        # [N_learnable, 512] - only learnable image prototypes
                    labels                      # [B, num_classes]
                )
        
        # Return combined prototypes for diversity loss
        return (cls1, cam1, cls2, cam2, cls3, cam3, cls4, cam4,
                projected_prototypes, self.k_list.cpu().tolist(), feature_map_for_diversity,
                cam_weights, projected_prototypes, text_features_out, contrastive_loss)     

