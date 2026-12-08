#!/bin/bash
#SBATCH --partition=inter
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --no-requeue
#SBATCH --time=2-00:00:00
# rundir=/project/theorie/a/A.Otaifi/runs/j1j2/r10_poor/consts   theorie variant (partition/gres overridable on the sbatch line: inter a40|a100|h100nvl|h200nvl, cip a40); body r10_consts_body.sh
export R=/project/theorie/a/A.Otaifi/runs/j1j2/r10_poor PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export MAXSEC_SEED=83700
bash $R/code/r10_consts_body.sh
