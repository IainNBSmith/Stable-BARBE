#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:20:00
#SBATCH --account=def-zaiane
#SBATCH --mail-user=ins@ualberta.ca
#SBATCH --mail-type=ALL

module load python/3.11
virtualenv $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

python experiments_stability.py BARBE 50 run-experiments Loan Employee-Attrition German-Credit COMPAS
