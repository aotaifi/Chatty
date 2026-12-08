#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_low_gpu_a40
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=1-12:00:00
# SYMMETRIC variant (both BC arms in sequence, as pp8_sym_train.sbatch). PADERBORN A40 COPY of pp8_train.sbatch (third copy in the pp8 race; same code, same spec): pure pair product 8x8, OUT = $P/train_pdb, resumable.
# usage (on login4): cd $P && sbatch --output=$P/train_pdb/slurm-%j.out pp8_train_pdb.sbatch     P = /scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
P=${P:-/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sym}; OUT=$P/train_pdb; CODE=$P/code; mkdir -p $OUT
PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0 JAX_COMPILATION_CACHE_DIR=$P/jaxcache
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $OUT/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/run_metadata.txt; exit 3; }
{ echo "job=$SLURM_JOB_ID dev=pdb host=$(hostname) start=$(date -Is) cpus=$SLURM_CPUS_PER_TASK"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; (cd $CODE; sha256sum pp8_train.py pp8_tinv.py rbmpp_lib.py spec_sym_pa.json spec_sym_aa.json); } >> $OUT/run_metadata.txt
cd $CODE; rc=0
for A in pa aa; do mkdir -p $OUT/bc_$A; grep -q STOP_REASON $OUT/bc_$A/train.log 2>/dev/null && { echo "[bc_$A] already finished, skipped" >> $OUT/train.log; continue; }; $PY pp8_train.py $OUT/bc_$A spec_sym_$A.json 2>&1 | tee -a $OUT/bc_$A/train.log | sed -u "s/^/[bc_$A] /" >> $OUT/train.log; r=${PIPESTATUS[0]}; echo "[bc_$A] exit=$r" >> $OUT/train.log; [ $r != 0 ] && rc=$r; done
echo "exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
