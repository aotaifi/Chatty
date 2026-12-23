#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# Paderborn copy of prof_k5.sbatch (efficiency audit). Partition, qos, gres on the command line; env TAG, CHUNKS (none = skip micro), BLOCKS, VARIANTS.
# usage (on Paderborn): sbatch --parsable --partition=gpu_a40 --qos=nhr_low_gpu_a40 --gres=gpu:a40:1 --export=ALL,TAG=pa40 --job-name=effa --output=$RT/out/%x-%j.out $RT/code/effaudit/prof_k5_pdb.sbatch
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
RT=/scratch/hpc-prf-ppdmrg/hpcalot/effaudit; C=$RT/code/effaudit; SNAP=$RT/data/code_snap; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
D=$RT/out/${TAG:?}; mkdir -p $D $RT/jaxcache_$TAG
export AUDIT_R0=$RT/data/ GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$RT/jaxcache_$TAG JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "job=${SLURM_JOB_ID:-} tag=$TAG host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $C/*.py $RT/code/k5/k5lib.py $RT/code/k4/k4lib.py; } >> $D/run_metadata.txt
cd $SNAP/ansatz; rc=0
echo "$(date -Is) PROGRESS start micro" >> $D/progress.txt
if [ "${CHUNKS:-}" != none ]; then $PY $C/prof_k5.py micro $D/micro.json --chunks ${CHUNKS:-8,16,32,64,128} ${MICRO_EXTRA:-} > $D/micro.log 2>&1 || rc=1; fi
echo "$(date -Is) PROGRESS micro rc=$rc" >> $D/progress.txt
for v in ${VARIANTS:-orig bucket sym symbucket}; do
  fl=""; case $v in bucket) fl="--bucket";; sym) fl="--sym";; symbucket) fl="--sym --bucket";; esac
  rm -rf $D/chain_$v; $PY $C/prof_k5.py chain $D/chain_$v --blocks ${BLOCKS:-4} $fl > $D/chain_$v.log 2>&1 || rc=1
  echo "$(date -Is) PROGRESS chain $v rc=$rc" >> $D/progress.txt
done
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $D/run_metadata.txt 2>/dev/null
echo "$(date -Is) PROFILE_DONE rc=$rc" >> $D/progress.txt; exit $rc
