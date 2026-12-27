#!/bin/bash
# Multi-seed robustness runs for e-Dozerformer (Exformer) on the four watershed stations.
# Configs are the Table 2 configs recovered from wandb (all seed 2023 originally).
# Checkpoint paths do not include the seed, so seeds of one station run sequentially;
# two stations run in parallel, one per GPU.
# Usage: bash scripts/seed_robustness.sh   then   python utils/eval_seeds.py

seeds=(2021 2022 2023 2024 2025)
exp=seed_robustness

# station | patch_size | embed_dim | patch_thres | anorm_thres
configs_gpu0=("Ross|12|8|1|0.9" "UpperPen|60|15|1|0.81")
configs_gpu1=("Saratoga|60|15|7|0.8" "SFC|60|15|1|0.65")

run_station() {
  local gpu=$1 cfg=$2
  IFS='|' read -r data patch_size embed_dim patch_thres anorm_thres <<< "$cfg"
  for seed in "${seeds[@]}"; do
    echo "=== $data | seed $seed | gpu $gpu"
    python run.py \
      --seed "$seed" \
      --exp_run "$exp" \
      --batch_size 24 \
      --data "$data" \
      --is_training 1 \
      --model dozerformer_Linear \
      --moving_avg '13, 17' \
      --seq_len 1440 \
      --label_len 96 \
      --pred_len 288 \
      --embed_dim "$embed_dim" \
      --learning_rate 5e-5 \
      --patch_size "$patch_size" \
      --local_window 2 \
      --stride 4 \
      --vary_len 1 \
      --mask dozer_ext_0 \
      --patch_thres "$patch_thres" \
      --fusion SUM \
      --anorm_thres "$anorm_thres" \
      --attn dozer \
      --gpu "$gpu" \
      --devices "$gpu"
  done
}

mkdir -p logs/seed_robustness
(for c in "${configs_gpu0[@]}"; do run_station 0 "$c"; done) > logs/seed_robustness/gpu0.log 2>&1 &
(for c in "${configs_gpu1[@]}"; do run_station 1 "$c"; done) > logs/seed_robustness/gpu1.log 2>&1 &
wait
printf '\a'
