# Adapted from PBIP by Qingchen Tang
# Modified for LUAD-HistoSeg

import torch.distributed as dist

import albumentations as A
from albumentations.pytorch import ToTensorV2

from datasets.luad import (
    LUADTrainingDataset,
    LUADTestDataset,
    LUADWSSSDataset
)


# =====================================================
# Weakly-supervised segmentation (WSSS)
# =====================================================
def get_wsss_dataset(cfg):

    MEAN, STD = get_mean_std(cfg.dataset.name)

    transform = {
        "train": A.Compose([
            A.Normalize(MEAN, STD),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(),
            ToTensorV2(transpose_mask=True),
        ]),
        "val": A.Compose([
            A.Normalize(MEAN, STD),
            ToTensorV2(transpose_mask=True),
        ])
    }

    train_dataset = LUADWSSSDataset(
        root=cfg.dataset.train_root,
        mask_name=cfg.dataset.mask_root,
        transform=transform["train"]
    )

    val_dataset = LUADTestDataset(
        root=cfg.dataset.val_root,
        split="val",
        transform=transform["val"]
    )

    return train_dataset, val_dataset


# =====================================================
# Classification
# =====================================================
def get_cls_dataset(cfg, split="val", p=0.5, enable_rotation=True, norm_mode="meanstd"):
    """
    Args:
        norm_mode: "meanstd" (default, full mean/std normalization) or
                   "div255"  (/255 only, matching WSSS-Tissue).
    """

    if norm_mode == "div255":
        # WSSS-Tissue style: just /255, mean=0, std=1
        norm_transform = A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])
    else:
        MEAN, STD = get_mean_std(cfg.dataset.name)
        norm_transform = A.Normalize(MEAN, STD)

    train_transforms = [
        norm_transform,
        A.HorizontalFlip(p=p),
        A.VerticalFlip(p=p),
    ]

    if enable_rotation:
        train_transforms.append(A.RandomRotate90())

    train_transforms.append(ToTensorV2(transpose_mask=True))

    transform = {
        "train": A.Compose(train_transforms),
        "val": A.Compose([
            norm_transform,
            ToTensorV2(transpose_mask=True),
        ]),
    }

    train_dataset = LUADTrainingDataset(
        img_root=cfg.dataset.train_root,
        transform=transform["train"]
    )
    print(f"> Split: {split}")
    # Map split names: "test" → test set, anything else → val set
    eval_split = "test" if split == "test" else "val"
    eval_dataset = LUADTestDataset(
        root=cfg.dataset.test_root if eval_split == "test" else cfg.dataset.val_root,
        split=eval_split,
        transform=transform["val"]
    )

    return train_dataset, eval_dataset


# =====================================================
# Mean / Std
# =====================================================
def get_mean_std(dataset):

    # LUAD-specific normalization statistics (computed from training data)
    norm = [
        [0.69251124, 0.50594388, 0.73529075],  # LUAD Mean
        [0.15472076, 0.22714891, 0.18765644]   # LUAD Std
    ]
    return norm[0], norm[1]


# =====================================================
# Distributed helper
# =====================================================
def all_reduced(x, n_gpus):
    dist.all_reduce(x)
    x /= n_gpus
