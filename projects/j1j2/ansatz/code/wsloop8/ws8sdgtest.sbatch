#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# known cases and cost of the seeded FN guide (ws8_sdgtest.py) on one A40 slice.  env: WS_SD (term dir), WALKERS, CONSTS, NROWS (64), WCHUNK (64), RUN.
set -uo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
R=${RUN:?}; export WS_SNAP=$SNAP GFMC_M1_CODE=$SNAP/m1 G8_PROD8=$WS_SD/t00.npz G8_PROD8_SHA=$(sha256sum $WS_SD/t00.npz | cut -d' ' -f1) G8_CONSTS=$CONSTS VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1 SDG_OUT=$R/sdgtest.json; mkdir -p $R/jaxcache
{ echo "host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } >> $R/run_metadata.txt
cd $SNAP/ansatz; $PY -I $C/ws8_sdgtest.py > $R/sdgtest.log 2>&1; rc=$?; echo "SDGTEST_DONE rc=$rc" >> $R/sdgtest.log; exit $rc
