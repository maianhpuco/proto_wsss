#!/bin/bash
#SBATCH --job-name=luad_train
#SBATCH --output=logs/luad_%j.out
#SBATCH --error=logs/luad_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --gres=gpu:1

# Edit SEED / paths as needed. Run from the proto_wsss/ root.
SEED=${SEED:-1}

mkdir -p logs results_luad/full

python3 main9_v3_highres.py \
    --config work_dirs/luad/classification/luad_configv8_backup_1_v7.yaml \
    --gpu 0 \
    --lora_r 8 --lora_alpha 16 --lora_dropout 0.0 \
    --input_size 448 \
    --seed "$SEED" \
    --results_dir results_luad/full
