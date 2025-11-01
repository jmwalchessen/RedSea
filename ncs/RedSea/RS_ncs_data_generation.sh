#!/bin/bash
# specify partition to run in (statds, phil, or cmist)
#SBATCH --partition statds
#SBATCH --ntasks 1

# number of CPUs you need:
#SBATCH --cpus-per-task 1

# amount of memory per CPU
# (total allocated is CPUs * memory)
#SBATCH --mem-per-cpu 32G

# number of GPUs you need
#SBATCH --gres=gpu:1

# maximum time limit for task (up to 48 hours max, 48:00:00)
#SBATCH --time=00:30:00

# email you when job is finished:
#SBATCH --mail-user=jwalches@andrew.cmu.edu
#SBATCH --mail-type=END

## Choose one:

# to run a Python script in a Conda environment called ENV
srun /home/export/jwalches/RSenv/bin/python3 RS_ncs_data_generation.py

#