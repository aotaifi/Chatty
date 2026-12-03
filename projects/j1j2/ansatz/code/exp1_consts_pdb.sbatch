#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --no-requeue
#SBATCH --time=01:15:00
# EXPERIMENT 1: alpha_S, E_S, w_S of the snapshot S = rb8_prod params_01000 by the SAME estimator that made consts.json for M1 (job 3832999, experiments/gfmc_fn_lattice/vmc_moments.py: 1024 chains, p=0/p=1 Lanczos moments,
# alpha = (mu3 - sqrt(mu3^2 + 4 mu2^3))/(2 mu2^2), E = <E_L>, w = lowest 2x2 eigenvector).  M1 used 2 seeds x 80 sweeps (56 min H100); here 2 seeds x 40 sweeps (M1's own 40-sweep prefix gave alpha -0.17398 vs -0.17543 final, 0.8%).
# usage (through exp1_submit.sh consts): sbatch --qos=<qos> --time=01:15:00 --job-name=exp1_consts --output=$R/run/consts/slurm-%j.out exp1_consts_pdb.sbatch
set -uo pipefail
R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r1; OUT=$R/run/consts/out; mkdir -p $OUT
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=8
{ echo job_id=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; sha256sum $R/inputs/params_S.npz $R/code/vmc/*.py; } > $OUT/run_metadata.txt
cd $R/code/vmc; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
$PY vmc_moments.py $OUT --params $R/inputs/params_S.npz --L 8 --proj translations --chains 1024 --sweeps 40 --seeds 1,2 --chunk 256 > $OUT/stdout.txt 2>&1; rc=$?
echo "exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt; echo "CONSTS_DONE exit=$rc" >> $OUT/progress.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
