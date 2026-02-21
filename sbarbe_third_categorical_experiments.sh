#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem-per-cpu=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=sbarbe_third_categorical_experiments_bias.out
#SBATCH --error=sbarbe_third_categorical_experiments_bias.err
#SBATCH --account=def-zaiane
#SBATCH --mail-user=ins@ualberta.ca
#SBATCH --mail-type=ALL

module load python/3.11
virtualenv $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

python -W ignore experiments_bias.py BARBE 50 run-experiments COMPAS Loan Employee-Attrition German-Credit

