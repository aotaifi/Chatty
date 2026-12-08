#!/bin/bash
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=01:30:00
#SBATCH --job-name=refcost
# Timing proxy of the refined FN guide (one exact Lanczos step on the stored psi_1) vs mode K on one card (refine_cost.py docstring).
# Placement (2026-12-08 01:03 sbatch --test-only): theorie A40 cip 11:32 today; Paderborn gpu_h100 normal 12-12 14:43; express out of minutes (brief);
#   Paderborn gpu_a40 starts now but the project's A40 grant is used up (1.04 of 1 h); inter A40/A100/2080Ti 12-13.  -> theorie A40.
# Memory: S1 grade peak GPU 2.96 GiB (blocks.jsonl, M 256); host RSS of s3_known on the same guides < 16 GB -> 32G.
# usage: tools/submit.sh RUN refine_cost_th.sbatch   (RUN = /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_refine_cost; code copied to RUN/code before submission)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_refine_cost; I=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/inputs; OUT=$R/out; mkdir -p $OUT
export GFMC_M1_CODE=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/code/m1 G8_PROD8=$I/params_final.npz G8_CONSTS=$I/consts.json GB_THETA=$I/theta_tail.npy S1_PROD8=$I/params_final.npz S1_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" > $OUT/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py); sha256sum $I/params_final.npz $I/consts.json $I/theta_PSI1.npy $I/X0_pair_0.npy; } >> $OUT/run_metadata.txt
cd $R/code
$PY refine_cost.py $OUT --M 256 --nref 256 --nref_s1 16 --nkc 2 --blocks 3 --burn 1 --maxsec 2400 > $OUT/refine_cost.log 2>&1; rc=$?
echo "$(date -Is) exit rc=$rc" >> $OUT/progress.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
