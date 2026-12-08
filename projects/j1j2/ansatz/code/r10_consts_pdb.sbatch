#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --no-requeue
#SBATCH --time=16:00:00
# rundir=/project/theorie/a/A.Otaifi/runs/j1j2/r10_poor/consts   (Paderborn copy: /scratch/hpc-prf-ppdmrg/hpcalot/r10_poor; body: r10_consts_body.sh, see its header)
export R=/scratch/hpc-prf-ppdmrg/hpcalot/r10_poor PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
export MAXSEC_SEED=26100
bash $R/code/r10_consts_body.sh
