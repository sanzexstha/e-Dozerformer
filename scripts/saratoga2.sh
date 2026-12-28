seeds=(2023)

masks=(dozer_ext_0)

lr=5e-5
model=dozerformer_Linear
patch_sizes=(60)
batch_size=24

# Dozer attention parameter sweeps (paired)
local_windows=(2)
strides=(4)

vary_len=1
train=1
fusion=SUM
anorm_thres_list=(0.8)
notes=None
exp=infer_exp

gpu=1
devices=1

for i in "${!local_windows[@]}"
do
  local_window=${local_windows[$i]}
  stride=${strides[$i]}
  echo "################################################################"
  echo "Config: local_window=$local_window | stride=$stride"
  echo "################################################################"

  for thres in "${anorm_thres_list[@]}"
  do
    for patch_size in "${patch_sizes[@]}"
    do
      for patch_thres in 7
      do
        for mask in "${masks[@]}"
        do
          for seed in "${seeds[@]}"
          do
            echo "================================================================"
            echo "Running Seed: $seed | Mask: $mask | patch_thres: $patch_thres / $patch_size | patch_size: $patch_size | lw: $local_window | st: $stride"
            echo "================================================================"

            for pred_len in 288
            do
              echo "Prediction Length: $pred_len"

              python run.py \
              --seed $seed \
              --batch_size $batch_size \
              --data Saratoga \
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
              --anorm_thres $thres  \
              --exp_run "$exp"
            done
          done
        done
      done
    done
  done
done
printf '\a'

#seeds=(2023)
#
## All mask types
##masks=(dozer dozer_ext_only dozer_ext_0 dozer_ext_null dozer_AND_ext extreme_mask)
#masks=(dozer_ext_0)
##masks=(dozer_ext_only dozer_ext_0 extreme_mask)
#
#lr=5e-5
##lr=0.001
#model=dozerformer_Linear
#patch_sizes=(60)
#batch_size=24
## Dozer attention parameters
#local_window=2
#stride=4
#vary_len=1
#train=1
#fusion=SUM
#anorm_thres_list=(0.8)
#notes=None
#exp=param_sen
#
#
#gpu=0
#devices=0
#for thres in "${anorm_thres_list[@]}"
#do
#  for patch_size in "${patch_sizes[@]}"
#  do
#    for patch_thres in 1
#    do
#      for mask in "${masks[@]}"
#      do
#        for seed in "${seeds[@]}"
#        do
#          echo "================================================================"
#          echo "Running Seed: $seed | Mask: $mask | patch_thres: $patch_thres / $patch_size | patch_size: $patch_size"
#          echo "================================================================"
#
#          for pred_len in 288
#          do
#            echo "Prediction Length: $pred_len"
#
#            python run.py \
#            --seed $seed \
#            --batch_size $batch_size \
#            --data Saratoga \
#            --is_training $train \
#            --model $model \
#            --moving_avg '13, 17' \
#            --seq_len 1440 \
#            --label_len 96 \
#            --pred_len $pred_len \
#            --embed_dim 15 \
#            --learning_rate $lr \
#            --patch_size $patch_size \
#            --local_window $local_window \
#            --stride $stride \
#            --vary_len $vary_len \
#            --mask $mask \
#            --patch_thres $patch_thres \
#            --gpu $gpu \
#            --devices $devices \
#            --notes "$notes" \
#            --fusion $fusion \
#            --anorm_thres $thres  \
#            --exp_run "$exp"
#          done
#        done
#      done
#    done
#  done
#done
#printf '\a'