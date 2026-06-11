#!/bin/bash


#SBATCH --job-name=8e
#SBATCH --partition=qcpu_23i 
#SBATCH -n 1
#SBATCH --mem 256G
#SBATCH --ntasks-per-node=1
##SBATCH --gres=gpu:1
#SBATCH --mail-type=end

#SBATCH --output=./log_info/attention_data2.out
#SBATCH --error=./log_info/attention_data2.err


python selet_data.py