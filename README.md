# proto_wsss — portable training package (LUAD + BCSS-WSSS)

Self-contained code to train the CONCH + LoRA prototype-based WSSS classifier on LUAD-HistoSeg
and BCSS-WSSS. Verified by isolated import-resolution check — every local module each script needs
is included; only external pip packages and the two datasets must be supplied separately (see below).

## What's included

```
proto_wsss/
├── main9_v3_highres.py                 # LUAD, full model (10 text + 10 learnable proto/class)
├── main9_v3_highres_luad_3proto.py     # LUAD, 3 text + 3 learnable proto/class
├── main9_v3_highres_luad_noimg.py      # LUAD ablation: text-only, --num_text_proto {1,3,10}, --ctx {4,8,16}
├── main9_v3_highres_bcss.py            # BCSS, full model (3 text + 3 learnable proto/class, default config)
├── main9_v3_highres_bcss_noimg.py      # BCSS ablation: text-only, --num_text_proto {1,3,10}, --ctx {4,8,16}
├── model/                              # CONCH adapter (base) + SegFormer-style mix_transformer backbone
├── modelv8_backup_1_v7_noimg_luad_ver6/  # ClsNetwork (the actual model) + its ConchAdapter/PromptLearner
├── src/                                # LoRA injection + LoRA-wrapped, resolution-upsampling CONCH adapter
├── utils/                              # losses, optimizer (PolyWarmupAdamW), TTA validate fns, misc
├── datasets/                           # LUAD / BCSS Dataset classes (no actual image data)
├── work_dirs/{luad,bcss}/classification/*.yaml   # configs (paths inside need editing, see below)
├── sbatch_templates/                   # example SLURM launch scripts
└── requirements.txt                    # exact pip versions used on the original cluster
```

## What's NOT included (must be supplied on the new server)

1. **The datasets themselves** (per your request):
   - LUAD-HistoSeg (`training/`, `val/`, `test/` folders of 224×224 PNGs, label encoded in filename
     as `[t e l a]` 4-digit binary string)
   - BCSS-WSSS (`training/`, `valid/`, `test/` folders, same filename-label convention, 4 classes
     TUM/STR/LYM/NEC)

2. **CONCH checkpoint** (`pytorch_model.bin`) — download separately:
   `pip install` the `conch` package (already in requirements.txt) gives you the code; the weights
   come from https://github.com/Mahmoodlab/CONCH (requires HuggingFace gated-model access).

3. **Python environment** — see `requirements.txt`. Also needs `torch`/`torchvision`/`torchaudio`
   (CUDA build) installed separately, matching your cluster's CUDA version — not pinned here since
   that's environment-specific. Install order:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # or your CUDA version
   pip install -r requirements.txt
   ```

## Before running: edit the 4 paths in each config YAML

Every file under `work_dirs/*/classification/*.yaml` has these absolute paths from the original
cluster — update them to point at your new server's dataset/checkpoint locations:

```yaml
clip:
  checkpoint_path: /project/hnguyen2/mvu9/pretrained_checkpoints/conch_checkpoints/pytorch_model.bin  # <- CONCH weights

dataset:
  train_root: /project/hnguyen2/mvu9/datasets/LUAD-HistoSeg/training         # <- LUAD only
  val_root:   /project/hnguyen2/mvu9/datasets/LUAD-HistoSeg                  # <- LUAD only
  test_root:  /project/hnguyen2/mvu9/datasets/LUAD-HistoSeg                  # <- LUAD only
  train_root: /project/hnguyen2/mvu9/datasets/weakly_sup_segmentation_datasets/BCSS-WSSS/training  # <- BCSS only
  val_root:   /project/hnguyen2/mvu9/datasets/weakly_sup_segmentation_datasets/BCSS-WSSS            # <- BCSS only
```

Files to edit: `luad_configv8_backup_1_v7.yaml`, `luad_configv8_backup_1_v7_3proto.yaml`,
`configv8_backup_1_v7.yaml`, `configv8_backup_1_v7_bs32.yaml`, `configv8_backup_1_v7_10proto.yaml`,
`configv8_backup_1_v7_10proto_bs32.yaml`.

The LUAD config also has an optional `palette_npy` field (only used by visualization scripts not
included here — safe to leave as-is or delete).

## Why there are two BCSS configs per proto-count (`*.yaml` vs `*_bs32.yaml`)

The original `configv8_backup_1_v7.yaml` / `configv8_backup_1_v7_10proto.yaml` use
`samples_per_gpu: 64`. Combined with `--input_size 448` (CONCH upsamples every image to 448×448
before the visual trunk), batch 64 **OOMs on a 32GB GPU** within the first training step. The
`_bs32.yaml` variants (batch 32) are the fixed versions — **use the `_bs32` configs**, kept both
only so the diff is visible. (LUAD's default `samples_per_gpu: 32` never had this problem.)

## How to run

```bash
# LUAD, full model, single seed
python3 main9_v3_highres.py \
    --config work_dirs/luad/classification/luad_configv8_backup_1_v7.yaml \
    --gpu 0 --lora_r 8 --lora_alpha 16 --input_size 448 --seed 1 \
    --results_dir results_luad/full

# LUAD, 3-proto variant
python3 main9_v3_highres_luad_3proto.py \
    --config work_dirs/luad/classification/luad_configv8_backup_1_v7_3proto.yaml \
    --gpu 0 --lora_r 8 --lora_alpha 16 --input_size 448 --seed 1 \
    --results_dir results_luad/3proto

# BCSS, full model (use the _bs32 config!)
python3 main9_v3_highres_bcss.py \
    --config work_dirs/bcss/classification/configv8_backup_1_v7_bs32.yaml \
    --gpu 0 --lora_r 8 --lora_alpha 16 --input_size 448 --seed 1 \
    --results_dir results_bcss/3proto

python3 main9_v3_highres_bcss.py \
    --config work_dirs/bcss/classification/configv8_backup_1_v7_10proto_bs32.yaml \
    --gpu 0 --lora_r 8 --lora_alpha 16 --input_size 448 --seed 1 \
    --results_dir results_bcss/10proto

# Ablations (text-only, no learnable image prototypes), --num_text_proto in {1,3,10}, --ctx in {4,8,16}
python3 main9_v3_highres_luad_noimg.py \
    --config work_dirs/luad/classification/luad_configv8_backup_1_v7.yaml \
    --gpu 0 --lora_r 8 --lora_alpha 16 --input_size 448 \
    --num_text_proto 10 --ctx 16 --seed 1 --results_dir results_luad_noimg/10proto

python3 main9_v3_highres_bcss_noimg.py \
    --config work_dirs/bcss/classification/configv8_backup_1_v7_bs32.yaml \
    --gpu 0 --lora_r 8 --lora_alpha 16 --input_size 448 \
    --num_text_proto 10 --ctx 16 --seed 1 --results_dir results_bcss_noimg/10proto
```

Each run trains 20 epochs (`cfg.train.epoch`), saves `best_cam.pth` to
`<work_dir>/checkpoints/<timestamp>-seed<N>/`, then runs full val+test evaluation and (if
`--results_dir` given) writes `seed<N>_results.json` with mIoU/mDice/FwIU + per-class breakdown.

**Known timing** (single GPU, no other jobs sharing the node): LUAD ≈ 9 min/epoch (~3h total).
BCSS ≈ 26 min/epoch (~8.7h total) — BCSS's `valid` split (3,418 images) is ~11x larger than LUAD's
(300 images), and TTA validation (6 views/image) runs every epoch, dominating BCSS's per-epoch
time even though raw training throughput is the same for both datasets (~1.1-1.2 it/s).

## SLURM templates

`sbatch_templates/` has two example job scripts (one LUAD, one BCSS) showing the resource request
pattern that worked well on the original cluster: `--gres=gpu:1 --cpus-per-task=5 --mem=40G`
(tuned to pack 8 jobs per 8-GPU/40-CPU/386GB-RAM node without CPU/memory oversubscription —
adjust to your new server's node shape).
