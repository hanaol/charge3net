#!/bin/bash
#SBATCH --job-name=loss_dist
#SBATCH --output=loss_distribution_analysis/logs/slurm_%j.out
#SBATCH --error=loss_distribution_analysis/logs/slurm_%j.err
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --constraint=gpu80
#SBATCH --mem=512G
#SBATCH --gres=gpu:4

module load anaconda3/2025.12
export CONDA_ENVS_PATH=/scratch/gpfs/ROSENGROUP/ho0950/conda_envs
conda activate $CONDA_ENVS_PATH/electrai_env

cd /scratch/gpfs/ROSENGROUP/ho0950/charge3net

export NNODES=8 
export NPROCS=4  # GPUs per node

srun python loss_distribution_analysis/launch_eval.py
