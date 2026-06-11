#!/bin/bash

# samples=(0 1 2 3 4)
# # 遍历不同的 sample 值
# for sample in "${samples[@]}"
# do
# /home/nancy_dong/project/project/probe_target_pre/dataset/new_data_0926/sample274
python  main.py\
    --adapter_model_name 'zhihan1996/DNABERT-2-117M' \
    --work_space "/home/nancy_dong/project/project/probe_target_pre/exps/last_make_1010"\
    --use_train_val_data '/home/nancy_dong/project/project/probe_target_pre/dataset/last_all_data0805_last'\
    --batch_size 128 \
    --probe 'QuerySeq' \
    --hit 'HitSeq' \
    --Depth 'Depth' \
    --encoding 'DNAModel' \
    --lr_scheduler cosine \
    --loss 'mse' \
    --epoch 300 \
    --alpha 64 \
    --num_workers 0\
    --lr_decay_min_lr 1e-5\
    ----indentity 'Identity' \
    # --load_path '/home/nancy_dong/project/project/probe_target_pre/dataset/last_all_data0805_last/my_model/version_1/checkpoints/Deph-best-epoch=0-val_spearman=0.5170.ckpt' \
    # --kfold $sample \
        

        # --split_self False \
        # --excel_file_path '/home/nancy_dong/project/project/probe_target_pre/dataset/data_splits/fold1_train10_train.xlsx' \

# done

