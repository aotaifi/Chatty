#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --time=1-12:00:00
# SYMMETRIC (translation-invariant singlet pairing, FN-lead 12-08 main arm) variant: trains BOTH boundary-condition arms in sequence,
#   bc_pa = periodic x / antiperiodic y (spec_sym_pa.json), then bc_aa = antiperiodic x and y (spec_sym_aa.json); OUT/<arm>/ each, all output also appended to OUT/train.log.
# PURE PAIR PRODUCT 8x8 (PI task 2026-12-08 18:06): one determinant, f real full 64x64, no RBM, no image sum (proj none), rb8_prod's trainer + plateau stop
# (ansatz/code/pp8_pure/pp8_train.py, spec_pp8.json = rb8_prod's SR family: lr 0.05->0.005, shift 1e-3->1e-2, max_dnorm 0.3, 8192 chains, seed 101).
# DEV=gpu|cpu (env); OUT = $R/train_$DEV; resumable (state.npz every 100 steps): resubmit the same launcher to continue.
# usage: tools/submit.sh R pp8_train.sbatch --export=ALL,DEV=gpu -p cip --gres=gpu:a40-16gb:1 -c 4 --mem=24G --job-name=pp8_gpu --output=R/train_gpu/slurm-%j.out
#        tools/submit.sh R pp8_train.sbatch --export=ALL,DEV=cpu -p cluster -c 32 --hint=nomultithread --mem=32G --job-name=pp8_cpu --output=R/train_cpu/slurm-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
DEV=${DEV:?gpu or cpu}; R=${R:-/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sym}; OUT=$R/train_$DEV; CODE=$R/code; mkdir -p $OUT
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0 JAX_COMPILATION_CACHE_DIR=$R/jaxcache_$DEV
if [ $DEV = gpu ]; then
  export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
  $PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $OUT/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/run_metadata.txt; exit 3; }
else
  export JAX_PLATFORMS=cpu
fi
{ echo "job=$SLURM_JOB_ID dev=$DEV host=$(hostname) start=$(date -Is) cpus=$SLURM_CPUS_PER_TASK"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null; lscpu | grep 'Model name'; (cd $CODE; sha256sum pp8_train.py pp8_tinv.py rbmpp_lib.py spec_sym_pa.json spec_sym_aa.json); } >> $OUT/run_metadata.txt
cd $CODE; rc=0
for A in pa aa; do mkdir -p $OUT/bc_$A; grep -q STOP_REASON $OUT/bc_$A/train.log 2>/dev/null && { echo "[bc_$A] already finished, skipped" >> $OUT/train.log; continue; }; $PY pp8_train.py $OUT/bc_$A spec_sym_$A.json 2>&1 | tee -a $OUT/bc_$A/train.log | sed -u "s/^/[bc_$A] /" >> $OUT/train.log; r=${PIPESTATUS[0]}; echo "[bc_$A] exit=$r" >> $OUT/train.log; [ $r != 0 ] && rc=$r; done
echo "exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
