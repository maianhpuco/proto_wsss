# Implementation adapted from PBIP by Qingchen Tang
# Source: https://github.com/QingchenTang/PBIP

"""CAM generation and visualization utilities — LUAD ver8_fix1_10proto (NO CRF)

  1. FG-only argmax (no BG channel in prediction) — matching PBIP
  2. HFlip × Multiply = 6 TTA views
  3. NO CRF post-processing (argmax only for both valid and test)
  4. BG-exclusion masking: pred[gt==4] = 4 (LUAD standard)
"""

import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import ttach as tta
from tqdm import tqdm
from PIL import Image
from torch.utils.data import DataLoader

from .evaluate import ConfusionMatrixAllClass
from .hierarchical_utils import merge_to_parent_predictions, merge_subclass_cams_to_parent
from .pyutils import AverageMeter


def fuse_cams_with_weights(cam2, cam3, cam4, cam_weights=None):
    """
    Fuse CAMs from three scales using either learned per-class weights or
    the legacy fixed coefficients.
    """
    if cam_weights is None:
        return 0.3 * cam2 + 0.3 * cam3 + 0.4 * cam4
    if cam_weights.shape[-1] > 3:
        cam_weights = cam_weights[..., -3:]
    cam_weights = cam_weights / (cam_weights.sum(dim=-1, keepdim=True) + 1e-8)
    w2 = cam_weights[..., 0].unsqueeze(-1).unsqueeze(-1)
    w3 = cam_weights[..., 1].unsqueeze(-1).unsqueeze(-1)
    w4 = cam_weights[..., 2].unsqueeze(-1).unsqueeze(-1)
    return w2 * cam2 + w3 * cam3 + w4 * cam4


def get_seg_label(cams, inputs, label):
    """Generate segmentation labels from CAMs"""
    with torch.no_grad():
        b, c, h, w = inputs.shape
        label = label.view(b, -1, 1, 1).cpu().data.numpy()
        cams = cams.cpu().data.numpy()
        cams = np.maximum(cams, 0)
        
        # Normalize CAMs to [0,1]
        channel_max = np.max(cams, axis=(2, 3), keepdims=True)
        channel_min = np.min(cams, axis=(2, 3), keepdims=True)
        cams = (cams - channel_min) / (channel_max - channel_min + 1e-6)
        cams = cams * label
        cams = torch.from_numpy(cams).float()
        
        # Resize to input dimensions
        cams = F.interpolate(cams, size=(h, w), mode="bilinear", align_corners=True)

    return cams



def validate_valid(model=None, data_loader=None, cfg=None, cls_loss_func=None):
    """Validation function with test-time augmentation WITHOUT CRF post-processing.
    Used during training for validation phase.
    
    FG-only argmax + BG-exclusion. No CRF."""
    model.eval()
    avg_meter = AverageMeter()
    fuse234_matrix = ConfusionMatrixAllClass(num_classes=cfg.dataset.cls_num_classes + 1)

    tta_transform = tta.Compose([
        tta.HorizontalFlip(),
        tta.Multiply(factors=[0.9, 1.0, 1.1])
    ])

    with torch.no_grad():
        for data in tqdm(data_loader,
                         total=len(data_loader), ncols=100, ascii=" >="):
            name, inputs, cls_label, labels = data
            inputs = inputs.cuda().float()
            b, c, h, w = inputs.shape
            labels = labels.cuda()
            cls_label = cls_label.cuda().float()

            outputs = model(inputs)
            cls1 = outputs[0]
            cls4 = outputs[6]
            k_list = outputs[9]
            cam_weights = outputs[11] if len(outputs) > 11 else None
            cls1 = merge_to_parent_predictions(cls1, k_list, method=cfg.train.merge_test)
            cls4 = merge_to_parent_predictions(cls4, k_list, method=cfg.train.merge_test)
            cls_loss = cls_loss_func(cls1, cls_label)
            cls4_acc_check = (torch.sigmoid(cls4) > 0.5).float()
            all_cls_acc4 = (cls4_acc_check == cls_label).all(dim=1).float().sum() / cls4_acc_check.shape[0] * 100
            avg_cls_acc4 = ((cls4_acc_check == cls_label).sum(dim=0) / cls4_acc_check.shape[0]).mean() * 100
            avg_meter.add({"all_cls_acc4": all_cls_acc4, "avg_cls_acc4": avg_cls_acc4, "cls_loss": cls_loss})
            
            fused_cams = []
            for tta_trans in tta_transform:
                augmented_tensor = tta_trans.augment_image(inputs)
                tta_outputs = model(augmented_tensor)
                cam2 = tta_outputs[3]
                cam3 = tta_outputs[5]
                cam4 = tta_outputs[7]
                k_list = tta_outputs[9]
                cam_weights = tta_outputs[11] if len(tta_outputs) > 11 else None

                cam2 = merge_subclass_cams_to_parent(cam2, k_list, method=cfg.train.merge_test)
                cam3 = merge_subclass_cams_to_parent(cam3, k_list, method=cfg.train.merge_test)
                cam4 = merge_subclass_cams_to_parent(cam4, k_list, method=cfg.train.merge_test)

                cam2 = get_seg_label(cam2, augmented_tensor, cls_label).cuda()
                cam2 = tta_trans.deaugment_mask(cam2)
                
                cam3 = get_seg_label(cam3, augmented_tensor, cls_label).cuda()
                cam3 = tta_trans.deaugment_mask(cam3)

                cam4 = get_seg_label(cam4, augmented_tensor, cls_label).cuda()
                cam4 = tta_trans.deaugment_mask(cam4)

                fused = fuse_cams_with_weights(cam2, cam3, cam4, cam_weights)
                fused_cams.append(fused.unsqueeze(dim=0))

            fuse234 = torch.cat(fused_cams, dim=0).mean(dim=0)

            # FG-only argmax (no BG channel)
            fuse_label234 = torch.argmax(fuse234, dim=1).long()
            
            # WSSS-Tissue BG-exclusion
            gt = labels.detach().clone()
            pred = fuse_label234.clone()
            pred[gt == 4] = 4
            
            fuse234_matrix.update(gt, pred)

    all_cls_acc4, avg_cls_acc4, cls_loss = avg_meter.pop('all_cls_acc4'), avg_meter.pop("avg_cls_acc4"), avg_meter.pop("cls_loss")

    _, _, iu_per_class, dice_per_class, _, fw_iu = fuse234_matrix.compute()

    mIoU = iu_per_class[:-1].mean().item() * 100
    mean_dice = dice_per_class[:-1].mean().item() * 100
    fw_iu = fw_iu.item() * 100

    model.train()
    return mIoU, mean_dice, fw_iu, iu_per_class, dice_per_class


def validate_test(model=None, data_loader=None, cfg=None, cls_loss_func=None):
    """Test evaluation with TTA but NO CRF post-processing.
    
    FG-only argmax + BG-exclusion. Argmax only (no CRF)."""
    model.eval()
    avg_meter = AverageMeter()
    fuse234_matrix = ConfusionMatrixAllClass(num_classes=cfg.dataset.cls_num_classes + 1)

    tta_transform = tta.Compose([
        tta.HorizontalFlip(),
        tta.Multiply(factors=[0.9, 1.0, 1.1])
    ])

    with torch.no_grad():
        for data in tqdm(data_loader,
                         total=len(data_loader), ncols=100, ascii=" >="):
            name, inputs, cls_label, labels = data
            inputs = inputs.cuda().float()
            b, c, h, w = inputs.shape
            labels = labels.cuda()
            cls_label = cls_label.cuda().float()

            outputs = model(inputs)
            cls1 = outputs[0]
            cls4 = outputs[6]
            k_list = outputs[9]
            cam_weights = outputs[11] if len(outputs) > 11 else None
            cls1 = merge_to_parent_predictions(cls1, k_list, method=cfg.train.merge_test)
            cls4 = merge_to_parent_predictions(cls4, k_list, method=cfg.train.merge_test)
            cls_loss = cls_loss_func(cls1, cls_label)
            cls4_acc_check = (torch.sigmoid(cls4) > 0.5).float()
            all_cls_acc4 = (cls4_acc_check == cls_label).all(dim=1).float().sum() / cls4_acc_check.shape[0] * 100
            avg_cls_acc4 = ((cls4_acc_check == cls_label).sum(dim=0) / cls4_acc_check.shape[0]).mean() * 100
            avg_meter.add({"all_cls_acc4": all_cls_acc4, "avg_cls_acc4": avg_cls_acc4, "cls_loss": cls_loss})
            
            fused_cams = []
            for tta_trans in tta_transform:
                augmented_tensor = tta_trans.augment_image(inputs)
                tta_outputs = model(augmented_tensor)
                cam2 = tta_outputs[3]
                cam3 = tta_outputs[5]
                cam4 = tta_outputs[7]
                k_list = tta_outputs[9]
                cam_weights = tta_outputs[11] if len(tta_outputs) > 11 else None

                cam2 = merge_subclass_cams_to_parent(cam2, k_list, method=cfg.train.merge_test)
                cam3 = merge_subclass_cams_to_parent(cam3, k_list, method=cfg.train.merge_test)
                cam4 = merge_subclass_cams_to_parent(cam4, k_list, method=cfg.train.merge_test)

                cam2 = get_seg_label(cam2, augmented_tensor, cls_label).cuda()
                cam2 = tta_trans.deaugment_mask(cam2)
                
                cam3 = get_seg_label(cam3, augmented_tensor, cls_label).cuda()
                cam3 = tta_trans.deaugment_mask(cam3)

                cam4 = get_seg_label(cam4, augmented_tensor, cls_label).cuda()
                cam4 = tta_trans.deaugment_mask(cam4)

                fused = fuse_cams_with_weights(cam2, cam3, cam4, cam_weights)
                fused_cams.append(fused.unsqueeze(dim=0))

            fuse234 = torch.cat(fused_cams, dim=0).mean(dim=0)

            # NO CRF — FG-only argmax directly
            fuse_label234 = torch.argmax(fuse234, dim=1).long()
            
            # WSSS-Tissue BG-exclusion
            gt = labels.detach().clone()
            pred = fuse_label234.clone()
            pred[gt == 4] = 4
            
            fuse234_matrix.update(gt, pred)

    all_cls_acc4, avg_cls_acc4, cls_loss = avg_meter.pop('all_cls_acc4'), avg_meter.pop("avg_cls_acc4"), avg_meter.pop("cls_loss")

    _, _, iu_per_class, dice_per_class, _, fw_iu = fuse234_matrix.compute()

    mIoU = iu_per_class[:-1].mean().item() * 100
    mean_dice = dice_per_class[:-1].mean().item() * 100
    fw_iu = fw_iu.item() * 100

    print(f"\n  [fix1_10proto] Test mIoU: {mIoU:.4f} (no CRF)")
    print(f"  [fix1_10proto] Per-class IoU: TE={iu_per_class[0].item()*100:.2f} NEC={iu_per_class[1].item()*100:.2f} LYM={iu_per_class[2].item()*100:.2f} TAS={iu_per_class[3].item()*100:.2f}")

    model.train()
    return mIoU, mean_dice, fw_iu, iu_per_class, dice_per_class
