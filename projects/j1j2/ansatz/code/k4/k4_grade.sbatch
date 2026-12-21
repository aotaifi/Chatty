#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-16gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --time=08:00:00
# K4 FN grade: guide t = psi_3 + alpha_4 (H - E_4) psi_3 (K4Guide, table kernel).  Array task j = chain j (seed 3101+j, X0_pair_j of r4/grade_seed/inputs, M 256, burn 30).
# env ARM: t (alpha_4, default) | a0 (alpha = 0, known case) | brk (alpha = +|alpha_4|, broken); BLOCKS (260), BURN (30).  Output $RUN/grade/$ARM/ST_j.  In-run stop (arm t only): k4_watch_stop.sh.
# usage: tools/submit.sh RUN k4_grade.sbatch --array=0-7%3 --export=ALL,ARM=t --time=08:00:00 --job-name=k4g_t --output=RUN/slurm/%x-%A_%a.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
J=${SLURM_ARRAY_TASK_ID:?}; ARM=${ARM:-t}; R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k4}; I=$R/inputs; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/k4
SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; X0=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/grade_seed/inputs/X0_pair_$J.npy
D=$R/grade/$ARM/ST_$J; mkdir -p $D $R/jaxcache; export K4_MODE=t K4_ARM=$ARM
AL=$($PY -c "import json;print(json.load(open('$I/consts_k4.json'))['alpha'])")
case $ARM in t) export K4_ALPHA=$AL;; a0) export K4_ALPHA=0.0;; brk) export K4_ALPHA=$($PY -c "print(abs($AL))");; *) echo bad ARM > $D/FAILED; exit 3;; esac
export STOP_FILE=$R/STOP_$ARM GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP G8_PROD8=$I/psi3_params.npz G8_PROD8_SHA=$(sha256sum $I/psi3_params.npz | cut -d' ' -f1) G8_CONSTS=$I/consts_k4.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "chain=$J arm=$ARM alpha=$K4_ALPHA job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $I/* $X0 $C/k4lib.py $C/k4_chain.py; } >> $D/run_metadata.txt
cd $SNAP/ansatz; $PY $C/k4_chain.py $D --kind P0 --params $I/psi3_params.npz --consts $I/consts_k4.json --X0 $X0 --M 256 --blocks ${BLOCKS:-260} --burn ${BURN:-30} --seed $((3101 + J)) --wchunk 64 > $D/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE arm=$ARM name=ST_$J rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/grade_done.txt; exit $rc
