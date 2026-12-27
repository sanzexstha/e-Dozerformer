# Random Seeds
seeds=(2023)

# Masks
masks=(dozer_ext_0)

lr=5e-4
model=dozerformer_Linear
patch_size=24

# Dozer attention parameters
local_window=3
stride=0
vary_len=1

# Patch thresholds
patches_thres=(2 3 4 5 6 7)
gpu=1
devices=1

# Prediction lengths
pred_lens=(24 36 48 60)

for patch_thres in "${patches_thres[@]}"
do
    for mask in "${masks[@]}"
    do
        for seed in "${seeds[@]}"
        do
            echo "================================================================"
            echo "Seed: $seed | Mask: $mask | Patch Threshold: $patch_thres"
            echo "================================================================"

            for pred_len in "${pred_lens[@]}"
            do
                python run.py \
                --seed $seed \
                --data ILI_labeled \
                --model $model \
                --moving_avg '13, 17' \
                --seq_len 120 \
                --label_len 24 \
                --pred_len $pred_len \
                --embed_dim 55 \
                --learning_rate $lr \
                --patch_size $patch_size \
                --local_window $local_window \
                --gpu "$gpu" \
                --devices "$devices" \
                --stride $stride \
                --vary_len $vary_len \
                --mask $mask \
                --
                --patch_thres $patch_thres
            done
        done
    done
done

for i in {1..3}
do
    printf "\a"
    sleep 0.4
done