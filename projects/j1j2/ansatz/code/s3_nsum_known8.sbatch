#!/bin/bash
#SBATCH --job-name=s3_nsum8
#SBATCH --partition=th-night
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_nsum_known/out/known8.log
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_nsum_known/out/known8.err
# 8x8 known cases (c), (d) of s3_targets --sign nsum on CPU (jax CPU; the local T1000 ran out of memory in the two-swap audit, 2.55 GB allocation). Code from the run's mirror (code = new, code_old = before 56911cc).
set -u
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_nsum_known; M=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_s3_known4/mirror
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$M/inputs/params_final.npz G8_CONSTS=$M/inputs/consts.json GB_THETA=$M/inputs/theta_tail.npy S1_PROD8=$M/inputs/params_final.npz S1_CONSTS=$M/inputs/consts.json
export G8_ALLOW_CPU=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache_cpu JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
echo "host $(hostname) job $SLURM_JOB_ID $(date -Is) cpu"; (cd $R; sha256sum code/s3_*.py code_old/s3_lib.py code_old/s3_targets.py)
$PY $R/code/s3_nsum_known8.py $R
rc=$?; echo "known8 exit $rc $(date -Is)"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P; exit $rc
