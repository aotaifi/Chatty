#!/bin/bash
#SBATCH --job-name=s3p_r1fit
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=12:00:00
# ROUND-1 COPY FIT on the 8x8 bad-start pool (r8x8_poor): d_1 = u_1 - 1, class = s3_fit RatNet8 (S1 inputs: spins, B_0 one-hop ratios), linear output, zero init; s3_fit.py UNCHANGED, spec = s3_fit defaults
# (55000 steps, mb 1024, lr 1e-3, net_seed 8000, lams 0/1e-4/1e-3/1e-2), only the target source is round 1's (spec.json: target lanczos of the staged fit_r1/targets).  No grade.
# Phase A: the B_0 inputs (lr, sg) on the 450,185 subsample rows (s3p_r1_inputs.py, known case: E_L from the inputs = rows.npz EL).  Phase B: s3_fit.py.
# Submitted twice (partition inter a40 / partition cip a40-16gb slice); the first job to start takes the lock fit_r1/LOCK (mkdir) and the other exits at once (the watcher also cancels the pending one).
# usage (through tools/submit.sh):  PART variants:  --partition=inter  |  --partition=cip --gres=gpu:a40-16gb:1 (override the gres line)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor; F=$R/fit_r1; CODE=$F/code; OUT=$F/out; mkdir -p $OUT
mkdir $F/LOCK 2>/dev/null || { echo "$(date -Is) job ${SLURM_JOB_ID} lock held by $(cat $F/LOCK/job 2>/dev/null): exit" >> $F/lock_log.txt; exit 0; }
echo ${SLURM_JOB_ID} > $F/LOCK/job
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; B0=/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz
export GFMC_M1_CODE=$CODE/m1 G8_PROD8=$B0 G8_CONSTS=$R/inputs/consts.json S1_PROD8=$B0 S1_CONSTS=$R/inputs/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=2 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
fail() { echo "$(date -Is) PREFLIGHT_FAIL $1" | tee -a $F/FAILED.txt; rm -f $F/LOCK/job; rmdir $F/LOCK 2>/dev/null; exit 4; }
[ "$(sha256sum $B0 | cut -c1-12)" = "aec38e374814" ] || fail "params sha256"
(cd $CODE && sha256sum -c ../CODE_SHA256.txt --quiet) || fail "code sha256"
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $OUT/run_metadata.txt 2>&1 || fail "no CUDA device"
{ echo job=${SLURM_JOB_ID}; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; cat $F/CODE_SHA256.txt; md5sum $F/spec.json $F/targets/*.npy; } >> $OUT/run_metadata.txt
cd $CODE
if ! grep -q 'S3P_R1_INPUTS DONE' $F/inputs/inputs.log 2>/dev/null; then
  $PY s3p_r1_inputs.py $R > $OUT/inputs_stdout.txt 2>&1; rc=$?; echo "$(date -Is) INPUTS_END rc=$rc $(grep -h 'S3P_R1_INPUTS DONE' $F/inputs/inputs.log | tail -1)" >> $F/fit_done.txt
  [ $rc = 0 ] || { echo "$(date -Is) S3P_R1_FIT_FAILED phase=inputs rc=$rc" >> $F/fit_done.txt; exit $rc; }
fi
$PY s3_fit.py $OUT $F/spec.json > $OUT/fit_stdout.txt 2>&1; rc=$?
if [ $rc = 0 ] && grep -q GATE_S3FIT $OUT/progress.txt; then echo "$(date -Is) S3P_R1_FIT_DONE rc=0 $(grep -h COST $OUT/progress.txt | tail -1 | cut -c1-200)" >> $F/fit_done.txt
else echo "$(date -Is) S3P_R1_FIT_FAILED phase=fit rc=$rc" >> $F/fit_done.txt; fi
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
