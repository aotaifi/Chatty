#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=00:12:00
# 10x10 grader known cases, second pass on the H100 (gradeL_known.py cases 1-4) after the harness fix (case 1: each chain its own X0 copy; broken = one f entry x (1+1e-12);
# case 2: 500 of the 1024 P0-chain walker configurations of r10_codeprobe + 250 random + 250 Neel-30).  Code: r10_codeprobe/code (re-staged).  No timing chains.
# rundir=/scratch/a/A.Otaifi/j1j2_runs/r10_known2
set -uo pipefail
R=/scratch/hpc-prf-ppdmrg/hpcalot/r10_codeprobe; I=$R/inputs; OUT=$R/known2; mkdir -p $OUT
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$I/params_rb8.npz G8_CONSTS=$I/consts_rb8.json GB_THETA=$I/none GK_P10=$I/params_04150.npz GK_RBLIB=$R/code/m1 GK_X0_8=$I/X0_8.npy GK_X10=$I/Xblocks_P0.npz
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py m1/*.py); sha256sum $I/*; } > $OUT/run_metadata.txt
cd $R/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; rk=-1
echo "$(date -Is) PROGRESS known cases start" >> $OUT/progress.txt
timeout 600 $PY gradeL_known.py $OUT/known --M8 64 --blocks8 3 > $OUT/known.log 2>&1; rk=$?
echo "$(date -Is) PROGRESS known cases rc=$rk $(grep GRADEL_KNOWN $OUT/known.log)" >> $OUT/progress.txt
echo "KNOWN2_DONE job=$SLURM_JOB_ID rc=$rk $(date -Is)" >> $OUT/known_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit 0
