#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-16gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=47:00:00
# FN grade of the SEEDED stored state (ws8_chain_sd.py: guide psi = Re[w (B_0 + sum_j a_j B_j)], terms in $WS_SD (ws8sdparams.py)); otherwise as ws8grade.sbatch.  FN grade of the BARE stored state psi_1 (T=1 symmetric pair product, 1024 images), s3_grade kind P0, pp8_pure stage A chain protocol (seed 3101+j, X0_pair_j, M 256, burn 30).
# usage: tools/submit.sh RUN ws8grade.sbatch --array=0-1 --time=12:00:00 --job-name=ws8grade --output=RUN/slurm/%x-%A_%a.out ; env BLOCKS (default 260), M (256), PARAMS.  Array task j = chain j; the in-run stop monitor (ws8_stop.py) is started by chain 0's task and touches RUN/STOP.
set -uo pipefail
J=${SLURM_ARRAY_TASK_ID:-${CHAIN:-0}}; R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r1/grade}; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
export WS_SD=${WS_SD:-$R/inputs/terms}; PP=$WS_SD/t00.npz; D=$R/grade/ST_$J; mkdir -p $D $R/jaxcache
export WS_SNAP=$SNAP WS_STOPFILE=$R/STOP GFMC_M1_CODE=$SNAP/m1 G8_PROD8=$PP G8_PROD8_SHA=$(sha256sum $PP | cut -d' ' -f1) G8_CONSTS=$R/inputs/pp_consts.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.9} OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "chain=$J job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $PP $SNAP/ansatz/s3_grade.py $SNAP/ansatz/s3_lib.py $C/ws8_chain_sd.py; } >> $D/run_metadata.txt
if [ "$J" = 0 ] && [ -z "${NOSTOP:-}" ]; then setsid nohup /project/theorie/a/A.Otaifi/ai-env/bin/python $C/ws8_stop.py $R/grade $R/STOP --maxhours 12 >> $R/stop_monitor.log 2>&1 < /dev/null & fi
cd $SNAP/ansatz; $PY $C/ws8_chain_sd.py $D --kind P0 --params $PP --consts $G8_CONSTS --X0 $R/inputs/X0_pair_$J.npy --M ${M:-256} --blocks ${BLOCKS:-260} --burn 30 --wchunk ${WCHUNK:-64} --seed $((3101 + J)) > $D/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=ST_$J rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/grade_done.txt; exit $rc
