# CONCH-native fg/bg feature extraction for ver6
# Replaces the MedCLIP-style approach (re-encoding masked images through visual encoder)
# with masked average pooling on CONCH's already-computed R4 features.
#
# Key differences from fgbg_feature.py (MedCLIP-style):
#   - No image re-encoding through CONCH visual encoder
#   - Uses R4 features [B, 512, 14, 14] from model's forward pass
#   - Masked average pooling instead of encode_image()
#   - More efficient (no extra forward pass)
#   - Gradients flow from contrastive loss → R4 → shared_decoder (better training signal)

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskAdapter_DynamicThreshold(nn.Module):
    """
    Converts continuous CAM values to binary masks using adaptive thresholding.
    
    For each CAM sample:
        1. Compute threshold: th = max(CAM) * alpha
        2. Create binary mask: mask[i] = 1 if CAM[i] >= th, else 0
    
    Input:  x [B, num_classes, H, W] — continuous CAM values
    Output: binary_mask [B, num_classes, H, W] — binary {0, 1}
    
    Args:
        alpha: Threshold multiplier (typically 0.3-0.7). threshold = max(CAM) * alpha
        mask_cam: If True, return CAM * binary_mask; if False, return binary_mask
    """
    def __init__(self, alpha, mask_cam=False):
        super(MaskAdapter_DynamicThreshold, self).__init__()
        self.alpha = alpha
        self.mask_cam = mask_cam
        print(f"MaskAdapter_DynamicThreshold: alpha={alpha}, mask_cam={mask_cam}")

    def forward(self, x):
        binary_mask = []
        for i in range(x.shape[0]):
            th = torch.max(x[i]) * self.alpha
            binary_mask.append(
                torch.where(x[i] >= th, torch.ones_like(x[0]), torch.zeros_like(x[0]))
            )
        binary_mask = torch.stack(binary_mask, dim=0)
        
        if self.mask_cam:
            return x * binary_mask
        else:
            return binary_mask


class ConchFeatureExtractor:
    """
    CONCH-native fg/bg feature extraction via masked average pooling.
    
    Instead of the MedCLIP-style approach (create masked images → re-encode through
    full CONCH visual encoder), this uses the model's already-computed R4 features
    [B, 512, H_r, W_r] with spatial masking from the CAMs.
    
    Flow:
        1. Downsample cam4_parent [B, 4, 224, 224] to R4 spatial size [B, 4, 14, 14]
        2. Apply MaskAdapter to get binary fg/bg masks [B, 4, 14, 14]
        3. For each (batch, class) pair where label=1:
           - fg_feat = masked_avg_pool(R4, cam_mask)    → [1, 512]
           - bg_feat = masked_avg_pool(R4, 1-cam_mask)  → [1, 512]
        4. L2-normalize all features
        5. Return stacked features for contrastive loss
    
    Advantages over MedCLIP-style approach:
        - No extra forward pass through CONCH visual encoder (more efficient)
        - Uses features already in the model's representation space
        - Gradients flow from contrastive loss back through R4 → shared_decoder
          (the decoder gets additional learning signal for class-discriminative features)
        - R4 features are already L2-normalized per-pixel from shared_decoder
    
    Args:
        mask_adapter: MaskAdapter_DynamicThreshold instance
    """
    def __init__(self, mask_adapter):
        self.mask_adapter = mask_adapter
    
    def process_batch(self, R4, cam_parent, label):
        """
        Extract fg/bg features using CONCH's already-computed R4 features.
        
        Args:
            R4: Refined CONCH features from model's forward pass
                [B, 512, H_r, W_r] — typically [B, 512, 14, 14]
                Already L2-normalized per-pixel (from shared_decoder)
            cam_parent: Parent-level CAMs (merged from subclass prototypes)
                [B, num_classes, H_c, W_c] — typically [B, 4, 224, 224]
            label: Multi-label binary tensor [B, num_classes]
                1 if class present in image, 0 otherwise
        
        Returns:
            dict with:
                'fg_features': [N, 512] — fg features for all (batch, class) pairs with label=1
                'bg_features': [N, 512] — bg features for all (batch, class) pairs with label=1
            Returns None if no positive labels in batch
        """
        # Early exit if no classes are present
        if not torch.any(label == 1):
            return None
        
        B, C, H_r, W_r = R4.shape  # [B, 512, 14, 14]
        
        # Downsample CAMs to match R4 spatial resolution
        # cam_parent: [B, num_classes, 224, 224] → [B, num_classes, 14, 14]
        cam_r = F.interpolate(
            cam_parent, size=(H_r, W_r), 
            mode='bilinear', align_corners=True
        )
        
        # Normalize CAMs to [0, 1] range per-sample before thresholding
        # This ensures consistent mask quality regardless of CAM scale
        cam_max = cam_r.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        cam_r_norm = cam_r / cam_max
        
        # Apply adaptive thresholding to get binary masks
        # cam_mask: [B, num_classes, 14, 14] — binary {0, 1}
        cam_mask = self.mask_adapter(cam_r_norm)
        
        # Find all (batch, class) pairs where the class is present
        batch_indices, class_indices = torch.where(label == 1)
        N = batch_indices.shape[0]  # Number of positive (batch, class) pairs
        
        if N == 0:
            return None
        
        # Select R4 features and masks for positive pairs
        R4_selected = R4[batch_indices]  # [N, 512, H_r, W_r]
        mask_selected = cam_mask[batch_indices, class_indices]  # [N, H_r, W_r]
        mask_selected = mask_selected.unsqueeze(1)  # [N, 1, H_r, W_r]
        
        # === Foreground: masked average pooling ===
        # Only average over pixels where mask=1 (foreground region)
        fg_weighted = R4_selected * mask_selected  # [N, 512, H_r, W_r]
        fg_sum = fg_weighted.sum(dim=[2, 3])  # [N, 512]
        fg_count = mask_selected.sum(dim=[2, 3]).clamp(min=1e-6)  # [N, 1]
        fg_features = fg_sum / fg_count  # [N, 512]
        
        # === Background: masked average pooling ===
        # Only average over pixels where mask=0 (background region)
        bg_mask = 1.0 - mask_selected  # [N, 1, H_r, W_r]
        bg_weighted = R4_selected * bg_mask  # [N, 512, H_r, W_r]
        bg_sum = bg_weighted.sum(dim=[2, 3])  # [N, 512]
        bg_count = bg_mask.sum(dim=[2, 3]).clamp(min=1e-6)  # [N, 1]
        bg_features = bg_sum / bg_count  # [N, 512]
        
        # L2-normalize for cosine-similarity-based contrastive loss
        fg_features = F.normalize(fg_features, dim=-1)
        bg_features = F.normalize(bg_features, dim=-1)
        
        return {
            'fg_features': fg_features,  # [N, 512]
            'bg_features': bg_features,  # [N, 512]
        }
