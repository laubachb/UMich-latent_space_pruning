#!/bin/bash
#SBATCH -p pdebug
#SBATCH -N 1
#SBATCH --ntasks-per-node=112
#SBATCH -t 00:55:00
#SBATCH -J lsp_pred
#SBATCH -o /p/lustre2/laubach2/UMich-latent_space_pruning/analysis/exploratory_predictors/run.%j.log
cd /p/lustre2/laubach2/UMich-latent_space_pruning
export PYTHONPATH=/p/lustre2/laubach2/UMich-latent_space_pruning
export OMP_NUM_THREADS=18 OPENBLAS_NUM_THREADS=18 MKL_NUM_THREADS=18
for e in Ni Cu Li Mo Si Ge; do
  .venv/bin/python analysis/exploratory_predictors/features.py $e analysis/exploratory_predictors/features_$e.csv &
done
wait
