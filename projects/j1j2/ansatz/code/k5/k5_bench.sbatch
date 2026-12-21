#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# K5 Phase A benchmark (k5_bench.py).  Partition/gres are given on the submit line.  usage: tools/submit.sh RUN k5_bench.sbatch --partition=... --gres=... --time=01:00:00 --job-name=k5bench --output=RUN/slurm/%x-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k5}; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/k5; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; mkdir -p $R/bench $R/jaxcache
export GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
TAG=${TAG:-bench}; { echo "job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $C/k5lib.py $C/k5_bench.py; } >> $R/bench/${TAG}_meta.txt
cd $SNAP/ansatz; $PY $C/k5_bench.py $R/bench/${TAG}.json > $R/bench/${TAG}.log 2>&1; rc=$?
echo "$(date -Is) BENCH_DONE tag=$TAG rc=$rc" >> $R/bench_done.txt; exit $rc
