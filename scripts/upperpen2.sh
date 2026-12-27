seeds=(2023)

# All mask types
#masks=(dozer dozer_ext_only dozer_ext_0 dozer_ext_null dozer_AND_ext extreme_mask)
masks=(dozer)
#masks=(dozer_ext_only dozer_ext_0 extreme_mask)

lr=5e-5
#lr=0.001
model=dozerformer_Linear
patch_sizes=(60)
batch_size=24
# Dozer attention parameters
local_windows=(0 2)
strides=(4 0)
vary_len=1
train=1
fusion=SUM
anorm_thres_list=(0.77)
notes=None
dataset=UpperPen
exp=ablation_comp_dozer

gpu=1
devices=1
#$(seq 1 $patch_size)  # 1..8 for patch 8, 1..16 for patch 16


for i in "${!local_windows[@]}"
do
  local_window=${local_windows[$i]}
  stride=${strides[$i]}
  echo "################################################################"
  echo "Config: local_window=$local_window | stride=$stride"
  echo "################################################################"
  for anorm_thres in "${anorm_thres_list[@]}"
  do
    for patch_size in "${patch_sizes[@]}"
    do
      for patch_thres in 1
      do
        for mask in "${masks[@]}"
        do
          for seed in "${seeds[@]}"
          do
            echo "================================================================"
            echo "Running Seed: $seed | Mask: $mask | patch_thres: $patch_thres / $patch_size | patch_size: $patch_size"
            echo "================================================================"

            for pred_len in 288
            do
              echo "Prediction Length: $pred_len"

              python run.py \
              --seed $seed \
              --batch_size $batch_size \
              --data $dataset \
              --is_training $train \
              --model $model \
              --moving_avg '13, 17' \
              --seq_len 1440 \
              --label_len 96 \
              --pred_len $pred_len \
              --embed_dim 15 \
              --learning_rate $lr \
              --patch_size $patch_size \
              --local_window $local_window \
              --stride $stride \
              --vary_len $vary_len \
              --mask $mask \
              --patch_thres $patch_thres \
              --gpu $gpu \
              --devices $devices \
              --notes "$notes" \
              --fusion $fusion \
              --anorm_thres $anorm_thres \
              --exp "$exp"
            done
          done
        done
      done
    done
  done
done
printf '\a'