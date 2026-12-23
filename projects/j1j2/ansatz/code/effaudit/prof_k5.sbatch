#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# efficiency audit profile of the K5 walker: micro (core s per call vs chunk) + 4 short fixed-seed chains (orig, bucket, sym, sym+bucket).  env TAG (output subdir), CHUNKS, BLOCKS.
# usage: tools/submit.sh RUN prof_k5.sbatch --partition=inter --gres=gpu:a40:1 --export=ALL,TAG=a40 --time=01:00:00 --job-name=effa_a40 --output=RUN/slurm/%x-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/efficiency_audit; C=/scratch/a/A.Otaifi/worktrees/Chatty/effaudit-2026-12-23/projects/j1j2/ansatz/code/effaudit; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; D=/scratch/a/A.Otaifi/efficiency_audit_data/${TAG:?}; mkdir -p $D $R/jaxcache_$TAG
export GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache_$TAG JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "job=${SLURM_JOB_ID:-} tag=$TAG host=$(hostname) $(date -Is) git=$(git -C $C rev-parse HEAD)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $C/*.py $C/../k5/k5lib.py $C/../k4/k4lib.py; } >> $R/job_meta.txt
cd $SNAP/ansatz; rc=0
echo "$(date -Is) PROGRESS start micro" >> $D/progress.txt
$PY $C/prof_k5.py micro $D/micro.json --chunks ${CHUNKS:-8,16,32,64,128} ${MICRO_EXTRA:-} > $D/micro.log 2>&1 || rc=1
echo "$(date -Is) PROGRESS micro rc=$rc" >> $D/progress.txt
for v in orig bucket sym symbucket; do
  fl=""; case $v in bucket) fl="--bucket";; sym) fl="--sym";; symbucket) fl="--sym --bucket";; esac
  rm -rf $D/chain_$v; $PY $C/prof_k5.py chain $D/chain_$v --blocks ${BLOCKS:-4} $fl > $D/chain_$v.log 2>&1 || rc=1
  echo "$(date -Is) PROGRESS chain $v rc=$rc" >> $D/progress.txt
done
echo "$(date -Is) PROFILE_DONE rc=$rc" >> $D/progress.txt; exit $rc
