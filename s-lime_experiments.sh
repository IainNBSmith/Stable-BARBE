#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --mem-per-cpu=2G
#SBATCH --time=24:00:00
#SBATCH --output=s-lime_experiments.out
#SBATCH --error=s-lime_experiments.err
#SBATCH --account=def-zaiane
#SBATCH --mail-user=ins@ualberta.ca
#SBATCH --mail-type=ALL

module load python/3.11
virtualenv $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

python -W ignore experiments_stability.py S-LIME 50 run-experiments Wine Breast-Cancer Spam
python -W ignore experiments_stability.py S-LIME 50 run-experiments Loan German-Credit Employee-Attrition COMPAS
