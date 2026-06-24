#!/usr/bin/env python

# Implementation adapted from PBIP by Qingchen Tang
# Source: https://github.com/QingchenTang/PBIP

'''
main9_v3_highres: CONCH + LoRA (main9_v1_conchlora) + higher input resolution.

Does NOT modify or overwrite main9_v1_conchlora.py or any of its dependencies
(model.py, conch_adapter_lora.py, validate*.py). The only architectural
change vs. main9_v1_conchlora.py: images are upsampled to --input_size
(default 448x448, CONCH's native pretraining resolution) right before they
reach the CONCH visual trunk, via a new adapter subclass
(src/conch_adapter_lora_highres.ConchAdapterLoRAHighRes). This gives the ViT
a 28x28 token grid instead of the 14x14 grid LUAD's native 224x224 patches
produce -- 4x more spatial positions for the FPN
(modelv8_backup_1_v7_noimg_luad_ver6.model.SegFormerFeaturePyramid) to
upsample from. No manual positional-embedding interpolation is needed:
CONCH's ViT trunk is built with dynamic_img_size=True (timm), so it already
resamples its positional embedding to whatever grid size the input produces
on every forward call -- and since 448 is CONCH's *native* pretraining
resolution, feeding 448x448 input means that resampling is an exact match
rather than an approximation (unlike at 224x224, where it's already being
downsampled every forward pass).

Explicitly does NOT add a learnable CAM-fusion gate (that's
main9_v2_camfusion.py / src/model_camfusion.ClsNetworkCAMFusion). This file
uses the same modelv8_backup_1_v7_noimg_luad_ver6.model.ClsNetwork as
main9_v1_conchlora.py, where `self.text_fusion` is always None, so cam2/cam3/
cam4 are always fused with the fixed 0.3/0.3/0.4 weights at inference time.

Everything else (10 text + 10 learnable = 20 prototypes/class,
CONCH-native contrastive loss, prototype orthogonality regularization,
fix1 FG-only argmax eval, no CRF) is identical to main9_v1_conchlora.py.

Usage:
  make main9_v3_highres GPU=0 LORA_R=8 LORA_ALPHA=16 INPUT_SIZE=448
'''



import argparse
import datetime
import os
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# === ver8: same model as ver6 (with R4 caching) — dynamic prototype count ===
from modelv8_backup_1_v7_noimg_luad_ver6.model import ClsNetwork
# === main9_v3_highres: LoRA-wrapped ConchAdapter that also upsamples images
# to --input_size before they reach the CONCH visual trunk ===
from src.conch_adapter_lora_highres import ConchAdapterLoRAHighRes

from utils.prototype_diversity_loss import SeparationClusterLoss
from utils.hierarchical_utils import (
    expand_parent_to_subclass_labels,
    merge_subclass_cams_to_parent,
    merge_to_parent_predictions,
    pair_features,
)
from utils.optimizer import PolyWarmupAdamW
from utils.pyutils import AverageMeter, set_seed
from utils.trainutils_luad import get_cls_dataset
# === fix1_10proto: FG-only argmax, NO CRF for test ===
from utils.validate8_backup_1_v7_luad_ver8_fix1_10proto import validate_valid, validate_test
# === CONCH-native fg/bg extraction ===
from utils.fgbg_feature_conch import ConchFeatureExtractor, MaskAdapter_DynamicThreshold
from utils.contrast_loss import InfoNCELossFG, InfoNCELossBG

from conch.open_clip_custom import create_model_from_pretrained
from torch.cuda.amp import GradScaler, autocast


# === Prototype orthogonality regularization ===
def prototype_orthogonality_loss(P):
    """
    Encourage prototype diversity by penalizing cosine similarity between prototypes.
    """
    P = F.normalize(P, dim=1)                          # [k, d]
    sim = P @ P.T                                       # [k, k]
    off_diag = sim - torch.eye(len(P), device=P.device)
    return off_diag.abs().mean()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0, help="gpu id")
    parser.add_argument("--resume", type=str, default=None, help="path to checkpoint")
    parser.add_argument("--local_rank", type=int, default=-1, help="local rank for distributed training")
    # === main9_v1_conchlora: LoRA hyperparameters for the CONCH visual trunk ===
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha (scale = alpha / r)")
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="LoRA dropout")
    parser.add_argument("--lora_blocks", type=str, default=None,
                         help="comma-separated 0-indexed ViT block indices to inject LoRA into "
                              "(default: all blocks)")
    # === main9_v3_highres: input resolution fed to the CONCH visual trunk ===
    parser.add_argument("--input_size", type=int, default=448,
                         help="resolution images are upsampled to before the CONCH visual trunk "
                              "(default 448, CONCH's native pretraining resolution; LUAD patches "
                              "are natively 224x224)")
    # === main9_v3_highres: seed sweeps (multi-seed runs) ===
    parser.add_argument("--seed", type=int, default=42, help="base random seed (set_seed(seed + rank))")
    parser.add_argument("--results_dir", type=str, default=None,
                         help="if set, write a per-run JSON summary (val+test mIoU/mDice/FwIU and "
                              "per-class IoU/Dice) to <results_dir>/seed<seed>_results.json")
    return parser.parse_args()


def get_device(gpu_id: int):
    return torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")


def setup_distributed():
    """Initialize distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        print(f"Distributed training: rank {rank}/{world_size}, local_rank {local_rank}")

    return rank, world_size, local_rank


def cleanup_distributed():
    """Cleanup distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()


def build_clip_model(cfg, device):
    clip_cfg = getattr(cfg, "clip", None)
    clip_cfg = OmegaConf.to_container(clip_cfg, resolve=True) if clip_cfg is not None else {}

    model_name = clip_cfg.get("model_name", "conch_ViT-B-16")
    checkpoint_path = clip_cfg.get("checkpoint_path")
    hf_hub = clip_cfg.get("hf_hub", "MahmoodLab/conch")

    # DIRECT CONCH LOADING
    model_conch, preprocess = create_model_from_pretrained(
        model_cfg=model_name,
        checkpoint_path=checkpoint_path,
        device=device,
        force_image_size=224,
        cache_dir="",
        hf_auth_token=None,
    )
    model_conch.eval()
    print("CONCH Loaded!")

    # === 10proto: 10 text prompts per class (full conceptual prompts) ===
    # 4 CLASSES — LUAD conceptual prompts (10 prompts per class → 40 text prototypes total)
    luad_conceptual_prompts = {
        # 0 — Tumor Epithelium (TE)
        0: [
            "dense epithelial cell clusters",
            "crowded malignant cells",
            "large irregular nuclei",
            "hyperchromatic tumor nuclei",
            "gland-like epithelial structures",
            "high cellularity tumor regions",
            "dark stained epithelial cells",
            "packed tumor cell nests",
            "epithelial cells with pleomorphic nuclei",
            "tumor regions with dense nuclei",
        ],
        # 1 — Necrosis (NEC)
        1: [
            "acellular eosinophilic regions",
            "pink amorphous necrotic tissue",
            "areas lacking visible nuclei",
            "necrotic regions with low cellularity",
            "washed-out tissue appearance",
            "irregular pale tissue regions",
            "fragmented nuclear debris",
            "cell debris without intact cells",
            "necrotic tissue with ghost-like structures",
            "homogeneous pink necrotic areas",
        ],
        # 2 — Lymphocytes (LYM)
        2: [
            "small round dark nuclei",
            "dense clusters of lymphocytes",
            "small blue immune cells",
            "high nuclear density immune regions",
            "compact lymphocytic aggregates",
            "uniform small nuclei cells",
            "dark tightly packed nuclei",
            "immune cell rich regions",
            "clusters of small round cells",
            "lymphocyte dense tissue areas",
        ],
        # 3 — Tumor-Associated Stroma (TAS)
        3: [
            "elongated spindle shaped cells",
            "fibrous pink stroma",
            "collagen rich connective tissue",
            "stromal regions with elongated nuclei",
            "low cellularity fibrous areas",
            "light pink stromal tissue",
            "connective tissue with sparse cells",
            "stromal regions with linear fibers",
            "fibroblast rich tissue areas",
            "stromal tissue with stretched nuclei",
        ],
    }
    class_prompts = luad_conceptual_prompts

    # === main9_v1_conchlora: LoRA-wrapped adapter (CONCH visual trunk stays
    # frozen at the base-weight level, but gets trainable low-rank deltas in
    # every block's attn.qkv / attn.proj / mlp.fc1 / mlp.fc2) ===
    lora_cfg = getattr(cfg, "lora", None)
    lora_r = getattr(lora_cfg, "r", 8) if lora_cfg is not None else 8
    lora_alpha = getattr(lora_cfg, "alpha", 16) if lora_cfg is not None else 16
    lora_dropout = getattr(lora_cfg, "dropout", 0.0) if lora_cfg is not None else 0.0
    lora_block_indices = getattr(lora_cfg, "block_indices", None) if lora_cfg is not None else None

    # === main9_v3_highres: input resolution fed to the CONCH visual trunk ===
    input_size = getattr(cfg, "input_size", 448)

    clip_adapter = ConchAdapterLoRAHighRes(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        device=device,
        class_prompts=class_prompts,
        prompt_n_ctx=16,
        prompt_position="end",
        freeze_conch=True,
        hf_hub=hf_hub,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_block_indices=lora_block_indices,
        input_size=input_size,
    )
    clip_adapter.to(device)
    print(f"[main9_v3_highres] CONCH visual trunk input resolution: {input_size}x{input_size}")
    return clip_adapter


def build_dataloaders(cfg, num_workers, world_size=1, rank=0):
    # === LUAD: use /255-only normalization ===
    train_dataset, val_dataset = get_cls_dataset(cfg, split="valid", norm_mode="div255")

    # Use DistributedSampler for multi-GPU training
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.samples_per_gpu,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        prefetch_factor=2,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.train.samples_per_gpu,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )
    return train_dataset, val_dataset, train_loader, val_loader


def build_model(cfg, device, clip_adapter=None):
    # === 10proto: 10 text prompts per class ===
    luad_conceptual_prompts = {
        # 0 — Tumor Epithelium (TE)
        0: [
            "dense epithelial cell clusters",
            "crowded malignant cells",
            "large irregular nuclei",
            "hyperchromatic tumor nuclei",
            "gland-like epithelial structures",
            "high cellularity tumor regions",
            "dark stained epithelial cells",
            "packed tumor cell nests",
            "epithelial cells with pleomorphic nuclei",
            "tumor regions with dense nuclei",
        ],
        # 1 — Necrosis (NEC)
        1: [
            "acellular eosinophilic regions",
            "pink amorphous necrotic tissue",
            "areas lacking visible nuclei",
            "necrotic regions with low cellularity",
            "washed-out tissue appearance",
            "irregular pale tissue regions",
            "fragmented nuclear debris",
            "cell debris without intact cells",
            "necrotic tissue with ghost-like structures",
            "homogeneous pink necrotic areas",
        ],
        # 2 — Lymphocytes (LYM)
        2: [
            "small round dark nuclei",
            "dense clusters of lymphocytes",
            "small blue immune cells",
            "high nuclear density immune regions",
            "compact lymphocytic aggregates",
            "uniform small nuclei cells",
            "dark tightly packed nuclei",
            "immune cell rich regions",
            "clusters of small round cells",
            "lymphocyte dense tissue areas",
        ],
        # 3 — Tumor-Associated Stroma (TAS)
        3: [
            "elongated spindle shaped cells",
            "fibrous pink stroma",
            "collagen rich connective tissue",
            "stromal regions with elongated nuclei",
            "low cellularity fibrous areas",
            "light pink stromal tissue",
            "connective tissue with sparse cells",
            "stromal regions with linear fibers",
            "fibroblast rich tissue areas",
            "stromal tissue with stretched nuclei",
        ],
    }
    class_prompts = luad_conceptual_prompts
    model = ClsNetwork(
        backbone=cfg.model.backbone.config,
        stride=cfg.model.backbone.stride,
        cls_num_classes=cfg.dataset.cls_num_classes,
        clip_adapter=clip_adapter,
        pretrained=cfg.train.pretrained,
        enable_text_fusion=getattr(cfg.model, "enable_text_fusion", True),
        text_prompts=class_prompts,
        fusion_dim=getattr(cfg.model, "fusion_dim", None),
        # Enable spatial aggregation on all CAM scales (cam1–cam4) for v8
        spatial_agg_all_scales=True,
    )
    return model.to(device)


def build_optimizer(cfg, model, trainable_params):
    return PolyWarmupAdamW(
        params=trainable_params,
        lr=cfg.optimizer.learning_rate,
        weight_decay=cfg.optimizer.weight_decay,
        betas=cfg.optimizer.betas,
        warmup_iter=cfg.scheduler.warmup_iter,
        max_iter=cfg.train.max_iters,
        warmup_ratio=cfg.scheduler.warmup_ratio,
        power=cfg.scheduler.power,
    )


def resume(args, model, optimizer, device):
    start_epoch = 0
    best_metric = 0.0

    if args.resume is None:
        print("\nStarting training from scratch.")
        return start_epoch, best_metric

    if not os.path.exists(args.resume):
        print(f"WARNING: Checkpoint file not found at {args.resume}. Starting from scratch.")
        return start_epoch, best_metric

    print(f"\nResuming training from checkpoint: {args.resume}")
    checkpoint = torch.load(args.resume, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=False)

    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        print("Optimizer state loaded successfully.")
    else:
        print("WARNING: Optimizer state not found in checkpoint. Starting with a fresh optimizer.")

    if "epoch" in checkpoint:
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from epoch: {start_epoch}")
    elif "iter" in checkpoint:
        iters_per_epoch = checkpoint.get("iters_per_epoch", 1)
        start_epoch = (checkpoint["iter"] + 1) // iters_per_epoch
        print(f"Resuming from epoch: {start_epoch} (computed from iteration)")
    else:
        print("WARNING: Epoch number not found in checkpoint. Starting from epoch 0.")

    if "best_mIoU" in checkpoint:
        best_metric = checkpoint["best_mIoU"]
        print(f"Loaded previous best mIoU: {best_metric:.4f}")

    return start_epoch, best_metric


def build_loss_components(cfg, device):
    """
    Build all loss components:
      - Image-level BCE-with-logits classification loss
      - CONCH-native fg/bg contrastive losses (InfoNCE)
      - ConchFeatureExtractor with mask adapter
      - Prototype orthogonality regularization weight
    """
    loss_function = nn.BCEWithLogitsLoss().to(device)

    # === CONCH-native contrastive loss components ===
    mask_adapter_alpha = getattr(cfg.train, "mask_adapter_alpha", 0.5)
    mask_adapter = MaskAdapter_DynamicThreshold(alpha=mask_adapter_alpha)

    feature_extractor = ConchFeatureExtractor(
        mask_adapter=mask_adapter,
    )

    fg_loss_fn = InfoNCELossFG(temperature=0.07).to(device)
    bg_loss_fn = InfoNCELossBG(temperature=0.07).to(device)

    # Warmup settings
    warmup_epochs = getattr(cfg.train, "learnable_prototype_warmup_epochs", 3)

    return {
        "cls": loss_function,
        "warmup_epochs": warmup_epochs,
        "feature_extractor": feature_extractor,
        "fg_loss_fn": fg_loss_fn,
        "bg_loss_fn": bg_loss_fn,
    }


def save_best(model, optimizer, best_metric, cfg, epoch, current_metric, iters_per_epoch):
    if current_metric <= best_metric:
        return best_metric, False
    best_metric = current_metric
    save_path = os.path.join(cfg.work_dir.ckpt_dir, "best_cam.pth")
    torch.save(
        {
            "cfg": cfg,
            "epoch": epoch,
            "iter": epoch * iters_per_epoch,
            "iters_per_epoch": iters_per_epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_mIoU": best_metric,
        },
        save_path,
        _use_new_zipfile_serialization=True,
    )
    return best_metric, True


def train(cfg, args, rank=0, world_size=1, local_rank=0):
    if rank == 0:
        print("\nInitializing training...")
        print("[main9_v3_highres] 10 text + 10 learnable = 20 prototypes/class")
        print("  k_list=[20,20,20,20]")
        print(f"  LoRA on CONCH visual trunk: r={cfg.lora.r}, alpha={cfg.lora.alpha}, "
              f"dropout={cfg.lora.dropout}, blocks={cfg.lora.block_indices or 'all'}")
        print(f"  Input resolution to CONCH visual trunk: {cfg.input_size}x{cfg.input_size} "
              f"(LUAD patches are native 224x224)")
        print("  Eval: fix1 FG-only argmax (no BG channel), no CRF")
        print("  CONCH-native contrastive + ortho loss on learnable_image_prototypes")
        print(f"  Seed: {args.seed}")
    torch.backends.cudnn.benchmark = True
    set_seed(args.seed + rank)

    device = torch.device(f"cuda:{local_rank}")
    if rank == 0:
        print(f"Using device: {device}")
    num_workers = min(10, os.cpu_count()) // max(world_size, 1)

    clip_model = build_clip_model(cfg, device)
    time0 = datetime.datetime.now().replace(microsecond=0)

    if rank == 0:
        print("\nPreparing datasets...")
    train_dataset, val_dataset, train_loader, val_loader = build_dataloaders(cfg, num_workers, world_size, rank)

    iters_per_epoch = len(train_loader)
    cfg.train.max_iters = cfg.train.epoch * iters_per_epoch
    cfg.train.eval_iters = iters_per_epoch
    cfg.scheduler.warmup_iter = cfg.scheduler.warmup_iter * iters_per_epoch

    model = build_model(cfg, device, clip_adapter=clip_model)

    # Wrap model with DDP for multi-GPU training
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # Use unwrapped model for param access
    model_for_params = model.module if world_size > 1 else model

    # Check trainable parameters before building optimizer
    trainable_params = [p for p in model_for_params.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model_for_params.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    if rank == 0:
        print(
            f"\nModel parameters: {trainable_count:,} trainable / {total_params:,} total "
            f"({100 * trainable_count / total_params:.2f}%)"
        )
        # === 10proto: Print prototype configuration ===
        print(f"Prototype config: {model_for_params.num_prototypes_per_class} text/class")
        print(f"  k_list (text+learnable): {model_for_params.k_list.tolist()}")
        print(f"  Total text prototypes: {model_for_params.total_prototypes}")
        print(f"  Learnable image prototypes: {model_for_params.learnable_image_prototypes.shape}")

    if len(trainable_params) == 0:
        raise ValueError("ERROR: No trainable parameters found! Check if model is properly initialized.")

    # Build optimizer with ONLY trainable parameters
    optimizer = build_optimizer(cfg, model_for_params, trainable_params)

    start_epoch, best_miou = resume(args, model_for_params, optimizer, device)

    losses = build_loss_components(cfg, device)
    loss_function = losses["cls"]
    feature_extractor = losses["feature_extractor"]
    fg_loss_fn = losses["fg_loss_fn"]
    bg_loss_fn = losses["bg_loss_fn"]

    # Contrastive loss weight from config (l5)
    l5 = getattr(cfg.train, "l5", 1.0)
    # === Prototype orthogonality loss weight ===
    l6 = getattr(cfg.train, "l6", 0.1)

    scaler = GradScaler()
    model.train()

    if rank == 0:
        print(f"\nStarting training... (l5={l5} contrastive, l6={l6} ortho)")

    for epoch in range(start_epoch, cfg.train.epoch):
        # Set epoch for DistributedSampler
        if world_size > 1:
            train_loader.sampler.set_epoch(epoch)

        phase_str = f"[TRAINING {epoch + 1}/{cfg.train.epoch}]"

        if rank == 0:
            print(f"\n{'='*80}")
            print(f"Epoch {epoch + 1}/{cfg.train.epoch} {phase_str}")
            print(f"{'='*80}")

        train_loss_sum = 0.0
        train_acc_sum = 0.0
        train_batch_count = 0
        all_train_preds = []
        all_train_labels = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}", ncols=120, leave=False)

        for batch_idx, (_, inputs, cls_labels, _) in enumerate(pbar):
            n_iter = epoch * iters_per_epoch + batch_idx

            inputs = inputs.to(device).float()
            cls_labels = cls_labels.to(device).float()

            with autocast():
                (
                    cls1,
                    cam1,
                    cls2,
                    cam2,
                    cls3,
                    cam3,
                    cls4,
                    cam4,
                    l_fea,
                    k_list,
                    feature_map_for_diversity,
                    cam_weights,
                    projected_prototypes,
                    text_features_out,
                    contrastive_loss_model,  # from model's own contrastive (unused)
                ) = model(inputs)

                cls1_merge = merge_to_parent_predictions(cls1, k_list, method=cfg.train.merge_train)
                cls2_merge = merge_to_parent_predictions(cls2, k_list, method=cfg.train.merge_train)
                cls3_merge = merge_to_parent_predictions(cls3, k_list, method=cfg.train.merge_train)
                cls4_merge = merge_to_parent_predictions(cls4, k_list, method=cfg.train.merge_train)

                loss1 = loss_function(cls1_merge, cls_labels)
                loss2 = loss_function(cls2_merge, cls_labels)
                loss3 = loss_function(cls3_merge, cls_labels)
                loss4 = loss_function(cls4_merge, cls_labels)

                cls_loss = (
                    cfg.train.l1 * loss1
                    + cfg.train.l2 * loss2
                    + cfg.train.l3 * loss3
                    + cfg.train.l4 * loss4
                )

                # === CONCH-native contrastive loss ===
                cam4_parent = merge_subclass_cams_to_parent(cam4, k_list, method=cfg.train.merge_train)
                cls_labels_for_fgbg = cls_labels  # [B, 4]
                R4_cached = model_for_params._cached_R4

                fg_loss = torch.tensor(0.0, device=device)
                bg_loss = torch.tensor(0.0, device=device)

                batch_info = feature_extractor.process_batch(
                    R4_cached, cam4_parent, cls_labels_for_fgbg
                )

                if batch_info is not None:
                    fg_features = batch_info['fg_features']
                    bg_features = batch_info['bg_features']

                    _, class_text_feats = text_features_out
                    class_text_feats_proj = model_for_params.text_proj(class_text_feats)  # [4, 512]
                    class_text_feats_proj = F.normalize(class_text_feats_proj, dim=-1)

                    set_info = pair_features(
                        fg_features, bg_features,
                        class_text_feats_proj,
                        cls_labels_for_fgbg
                    )

                    fg_paired = set_info['fg_features']   # [N, D]
                    bg_paired = set_info['bg_features']   # [N, D]
                    fg_pro = set_info['fg_text']           # [N, D]
                    bg_pro = set_info['bg_text']           # [N, 3, D]

                    fg_loss = fg_loss_fn(fg_paired, fg_pro, bg_pro)
                    bg_loss = bg_loss_fn(bg_paired, fg_pro, bg_pro)

                # === Prototype orthogonality loss ===
                ortho_loss = prototype_orthogonality_loss(
                    model_for_params.learnable_image_prototypes
                )

                # Total loss: cls + l5*(contrastive + cam_reg) + l6*ortho
                loss = (
                    cls_loss
                    + (fg_loss + bg_loss + 0.0005 * torch.mean(cam4)) * l5
                    + ortho_loss * l6
                )

            if (
                loss is None
                or not torch.is_tensor(loss)
                or not loss.requires_grad
                or not torch.isfinite(loss)
            ):
                if loss is not None and torch.is_tensor(loss) and not torch.isfinite(loss):
                    print(f"WARNING: loss is not finite at epoch {epoch+1} batch {batch_idx}, skipping")
                continue

            optimizer.zero_grad(set_to_none=True)
            scaled_loss = scaler.scale(loss)
            scaled_loss.backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += loss.item()
            cls_pred4 = (torch.sigmoid(cls4_merge) > 0.5).float()
            all_cls_acc4 = (cls_pred4 == cls_labels).all(dim=1).float().mean() * 100
            train_acc_sum += all_cls_acc4.item()
            train_batch_count += 1

            all_train_preds.append(torch.sigmoid(cls4_merge).detach().cpu().numpy())
            all_train_labels.append(cls_labels.detach().cpu().numpy())

            cur_lr = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{cur_lr:.2e}",
                    "acc": f"{all_cls_acc4:.1f}%",
                }
            )

        avg_train_loss = train_loss_sum / train_batch_count if train_batch_count > 0 else 0.0
        avg_train_acc = train_acc_sum / train_batch_count if train_batch_count > 0 else 0.0

        if len(all_train_preds) > 0:
            train_preds = np.concatenate(all_train_preds, axis=0)
            train_labels = np.concatenate(all_train_labels, axis=0)
            try:
                valid_cols = [c for c in range(train_labels.shape[1]) if len(np.unique(train_labels[:, c])) > 1]
                if len(valid_cols) > 0:
                    train_auc = roc_auc_score(train_labels[:, valid_cols], train_preds[:, valid_cols], average="macro")
                else:
                    train_auc = 0.0
            except Exception:
                train_auc = 0.0
        else:
            train_auc = 0.0

        # Synchronize before validation
        if world_size > 1:
            dist.barrier()

        # Only rank 0 runs full validation (validate_valid uses TTA which is expensive)
        if rank == 0:
            # Validation without CRF
            val_mIoU, val_mean_dice, val_fw_iu, val_iu_per_class, val_dice_per_class = validate_valid(
                model=model.module if world_size > 1 else model,
                data_loader=val_loader,
                cfg=cfg,
                cls_loss_func=loss_function,
            )

        # Compute validation loss, accuracy, and AUC (all ranks)
        model.eval()
        val_preds_list = []
        val_labels_list = []
        val_loss_sum = 0.0
        val_batch_count = 0
        val_correct_all = 0
        val_total_samples = 0

        with torch.no_grad():
            for _, inputs, cls_labels, _ in val_loader:
                inputs = inputs.to(device).float()
                cls_labels = cls_labels.to(device).float()

                with autocast():
                    outputs = model(inputs)
                    cls1 = outputs[0]
                    cls4 = outputs[6]
                    k_list = outputs[9]
                    cls1_merge = merge_to_parent_predictions(cls1, k_list, method=cfg.train.merge_test)
                    cls4_merge = merge_to_parent_predictions(cls4, k_list, method=cfg.train.merge_test)
                    val_cls_loss = loss_function(cls4_merge, cls_labels)
                    val_loss_sum += val_cls_loss.item()
                    val_batch_count += 1

                    cls_pred4 = (torch.sigmoid(cls4_merge) > 0.5).float()
                    all_correct = (cls_pred4 == cls_labels).all(dim=1).float()
                    val_correct_all += all_correct.sum().item()
                    val_total_samples += all_correct.shape[0]

                    val_preds_list.append(torch.sigmoid(cls4_merge).cpu().numpy())
                    val_labels_list.append(cls_labels.cpu().numpy())

        model.train()

        avg_val_loss = val_loss_sum / val_batch_count if val_batch_count > 0 else 0.0
        val_acc = (val_correct_all / val_total_samples * 100) if val_total_samples > 0 else 0.0

        if len(val_preds_list) > 0:
            val_preds = np.concatenate(val_preds_list, axis=0)
            val_labels = np.concatenate(val_labels_list, axis=0)
            try:
                valid_cols = [c for c in range(val_labels.shape[1]) if len(np.unique(val_labels[:, c])) > 1]
                if len(valid_cols) > 0:
                    val_auc = roc_auc_score(val_labels[:, valid_cols], val_preds[:, valid_cols], average="macro")
                else:
                    val_auc = 0.0
            except Exception:
                val_auc = 0.0
            val_per_class_pred = (val_preds > 0.5).astype(float)
            val_mean_cls_acc = ((val_per_class_pred == val_labels).mean(axis=0)).mean() * 100
        else:
            val_auc = 0.0
            val_mean_cls_acc = 0.0

        if rank == 0:
            print(f"\nTraining Metrics: Loss={avg_train_loss:.4f} | Acc={avg_train_acc:.2f}% | AUC={train_auc:.4f}")
            print(f"Validation Metrics: Loss={avg_val_loss:.4f} | Acc(all)={val_acc:.2f}% | Acc(mean)={val_mean_cls_acc:.2f}% | AUC={val_auc:.4f}")

            print(f"\nSegmentation Metrics: >>  mIoU: {val_mIoU:.4f}")
            print(f"mDice: {val_mean_dice:.4f}, FwIU: {val_fw_iu:.4f}")

            val_iu_list = val_iu_per_class.cpu().numpy() if hasattr(val_iu_per_class, "cpu") else val_iu_per_class
            val_dice_list = val_dice_per_class.cpu().numpy() if hasattr(val_dice_per_class, "cpu") else val_dice_per_class

            luad_class_names = ["TE", "NEC", "LYM", "TAS", "BG"]
            print(f"\n  {'Per-Class Dice:':<20}", end="")
            for i in range(len(val_dice_list)):
                label = luad_class_names[i] if i < len(luad_class_names) else f"C{i}"
                print(f"{label}: {val_dice_list[i]*100:.2f}%", end="  ")
            print()

            print(f"  {'Per-Class IoU:':<20}", end="")
            for i in range(len(val_iu_list)):
                label = luad_class_names[i] if i < len(luad_class_names) else f"C{i}"
                print(f"{label}: {val_iu_list[i]*100:.2f}%", end="  ")
            print()

            current_miou = val_mIoU
            best_miou, saved = save_best(model_for_params, optimizer, best_miou, cfg, epoch, current_miou, iters_per_epoch)

            if saved:
                save_path = os.path.join(cfg.work_dir.ckpt_dir, "best_cam.pth")
                print(f"\n✓ Checkpoint SAVED: mIoU={current_miou:.4f} (improved from {best_miou:.4f})")
            else:
                print(f"\n○ Checkpoint not saved: mIoU={current_miou:.4f} (best: {best_miou:.4f})")

    torch.cuda.empty_cache()

    if rank == 0:
        end_time = datetime.datetime.now()
        total_training_time = end_time - time0
        print(f"\nTotal training time: {total_training_time}")

        final_evaluation(cfg, device, num_workers, model_for_params, loss_function, args)


def _classification_acc(model, data_loader, cfg, device):
    model.eval()
    correct_all = 0
    total_samples = 0
    with torch.no_grad():
        for _, inputs, cls_labels, _ in data_loader:
            inputs = inputs.to(device).float()
            cls_labels = cls_labels.to(device).float()
            with autocast():
                outputs = model(inputs)
                cls4 = outputs[6]
                k_list = outputs[9]
                cls4_merge = merge_to_parent_predictions(cls4, k_list, method=cfg.train.merge_test)
                cls_pred4 = (torch.sigmoid(cls4_merge) > 0.5).float()
                all_correct = (cls_pred4 == cls_labels).all(dim=1).float()
                correct_all += all_correct.sum().item()
                total_samples += all_correct.shape[0]
    model.train()
    return (correct_all / total_samples * 100) if total_samples > 0 else 0.0


def _print_split_results(split_name, mIoU, mean_dice, fw_iu, iu_per_class, dice_per_class, acc):
    luad_class_names = ["TE", "NEC", "LYM", "TAS", "BG"]
    print(f"\n{split_name} results (no CRF):")
    print(f"{split_name} mIoU: {mIoU:.4f}")
    print(f"{split_name} Mean Dice: {mean_dice:.4f}")
    print(f"{split_name} FwIU: {fw_iu:.4f}")
    print(f"{split_name} Acc: {acc:.2f}%")

    print(f"\nPer-class IoU scores ({split_name}, FG classes + BG):")
    for i, score in enumerate(iu_per_class):
        label = luad_class_names[i] if i < len(luad_class_names) else f"Class {i}"
        print(f"  {label}: {score*100:.4f}")

    print(f"\nPer-class Dice scores ({split_name}, FG classes + BG):")
    for i, score in enumerate(dice_per_class):
        label = luad_class_names[i] if i < len(luad_class_names) else f"Class {i}"
        print(f"  {label}: {score*100:.4f}")


def final_evaluation(cfg, device, num_workers, model, loss_function, args=None):
    """Post-training evaluation on BOTH the validation set and the test set (no CRF)."""
    print("\n" + "=" * 80)
    print("POST-TRAINING EVALUATION (main9_v3_highres)")
    print("=" * 80)

    # Load best model checkpoint before evaluating either split
    best_model_path = os.path.join(cfg.work_dir.ckpt_dir, "best_cam.pth")
    if os.path.exists(best_model_path):
        print(f"Loading best model from: {best_model_path}")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        best_epoch = checkpoint.get("epoch", "unknown")
        print(f"Best model loaded successfully! (Saved at epoch: {best_epoch})")
    else:
        print("Warning: Best model checkpoint not found, using current model state")
        print(f"Expected path: {best_model_path}")

    # === 1. Validation set ===
    print("\nPreparing validation dataset...")
    _, val_dataset = get_cls_dataset(cfg, split="val", enable_rotation=False, p=0.0, norm_mode="div255")
    print(f"Validation dataset loaded: {len(val_dataset)} samples")
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.train.samples_per_gpu, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True,
    )

    print("\n1. Evaluating on validation dataset...")
    print("-" * 50)
    val_mIoU, val_mean_dice, val_fw_iu, val_iu_per_class, val_dice_per_class = validate_valid(
        model=model, data_loader=val_loader, cfg=cfg, cls_loss_func=loss_function
    )
    val_acc = _classification_acc(model, val_loader, cfg, device)
    _print_split_results("Validation", val_mIoU, val_mean_dice, val_fw_iu,
                          val_iu_per_class, val_dice_per_class, val_acc)

    # === 2. Test set ===
    print("\nPreparing test dataset...")
    _, test_dataset = get_cls_dataset(cfg, split="test", enable_rotation=False, p=0.0, norm_mode="div255")
    print(f"Test dataset loaded: {len(test_dataset)} samples")
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.train.samples_per_gpu, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=True,
    )

    print("\n2. Evaluating on test dataset...")
    print("-" * 50)
    test_mIoU, test_mean_dice, test_fw_iu, test_iu_per_class, test_dice_per_class = validate_test(
        model=model, data_loader=test_loader, cfg=cfg, cls_loss_func=loss_function
    )
    test_acc = _classification_acc(model, test_loader, cfg, device)
    _print_split_results("Test", test_mIoU, test_mean_dice, test_fw_iu,
                          test_iu_per_class, test_dice_per_class, test_acc)

    print("\n" + "=" * 80)
    print("SUMMARY (main9_v3_highres, no CRF)")
    print(f"  Validation mIoU: {val_mIoU:.4f}   |   Test mIoU: {test_mIoU:.4f}")
    print("=" * 80)
    print("Evaluation complete. (main9_v3_highres)")
    print("=" * 80)

    # === Multi-seed sweeps: write a per-run JSON summary for aggregation ===
    if args is not None and getattr(args, "results_dir", None):
        import json

        luad_class_names = ["TE", "NEC", "LYM", "TAS", "BG"]

        def _per_class_dict(arr):
            arr = arr.cpu().numpy() if hasattr(arr, "cpu") else arr
            return {luad_class_names[i] if i < len(luad_class_names) else f"C{i}": float(arr[i]) * 100
                    for i in range(len(arr))}

        results = {
            "seed": args.seed,
            "input_size": cfg.input_size,
            "lora_r": cfg.lora.r,
            "lora_alpha": cfg.lora.alpha,
            "lora_dropout": cfg.lora.dropout,
            "checkpoint": os.path.join(cfg.work_dir.ckpt_dir, "best_cam.pth"),
            "validation": {
                "mIoU": float(val_mIoU),
                "mean_dice": float(val_mean_dice),
                "fw_iu": float(val_fw_iu),
                "acc": float(val_acc),
                "per_class_iou": _per_class_dict(val_iu_per_class),
                "per_class_dice": _per_class_dict(val_dice_per_class),
            },
            "test": {
                "mIoU": float(test_mIoU),
                "mean_dice": float(test_mean_dice),
                "fw_iu": float(test_fw_iu),
                "acc": float(test_acc),
                "per_class_iou": _per_class_dict(test_iu_per_class),
                "per_class_dice": _per_class_dict(test_dice_per_class),
            },
        }

        os.makedirs(args.results_dir, exist_ok=True)
        results_path = os.path.join(args.results_dir, f"seed{args.seed}_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[main9_v3_highres] Results JSON written to: {results_path}")


def main():
    args = parse_args()
    rank, world_size, local_rank = setup_distributed()

    cfg = OmegaConf.load(args.config)
    cfg.work_dir.dir = os.path.dirname(args.config)

    # === main9_v1_conchlora: stash LoRA hyperparameters onto cfg ===
    lora_block_indices = None
    if args.lora_blocks is not None:
        lora_block_indices = [int(x) for x in args.lora_blocks.split(",") if x.strip() != ""]
    cfg.lora = {
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "block_indices": lora_block_indices,
    }

    # === main9_v3_highres: stash input resolution onto cfg ===
    cfg.input_size = args.input_size

    # Seed suffix avoids checkpoint-dir collisions when multiple seeds are
    # launched in parallel (across tmux sessions) within the same minute.
    timestamp = "{0:%Y-%m-%d-%H-%M}-seed{1}".format(datetime.datetime.now(), args.seed)

    # Create timestamped directories for both checkpoints and predictions
    cfg.work_dir.ckpt_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.ckpt_dir, timestamp)
    cfg.work_dir.pred_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.pred_dir, timestamp)

    if rank == 0:
        os.makedirs(cfg.work_dir.dir, exist_ok=True)
        os.makedirs(cfg.work_dir.ckpt_dir, exist_ok=True)
        os.makedirs(cfg.work_dir.pred_dir, exist_ok=True)

    # Ensure rank 0 creates dirs before other ranks proceed
    if world_size > 1:
        dist.barrier()

    if rank == 0:
        print("\nArgs:", args)
        print("\nConfigs:", cfg)
        print(f"\nDistributed: {world_size} GPUs")

    try:
        train(cfg=cfg, args=args, rank=rank, world_size=world_size, local_rank=local_rank)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
