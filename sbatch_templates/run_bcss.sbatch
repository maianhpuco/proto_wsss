#!/bin/bash
#SBATCH --job-name=bcss_train
#SBATCH --output=logs/bcss_%j.out
#SBATCH --error=logs/bcss_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --gres=gpu:1

# Edit SEED / paths as needed. Run from the proto_wsss/ root.
# IMPORTANT: use the _bs32 config -- the original samples_per_gpu=64 OOMs at
# --input_size 448 (batch 64 x 448x448 needs >32GB). See README.md.
SEED=${SEED:-1}

mkdir -p logs results_bcss/10proto

python3 main9_v3_highres_bcss.py \
    --config work_dirs/bcss/classification/configv8_backup_1_v7_10proto_bs32.yaml \
    --gpu 0 \
    --lora_r 8 --lora_alpha 16 --lora_dropout 0.0 \
    --input_size 448 \
    --seed "$SEED" \
    --results_dir results_bcss/10proto
