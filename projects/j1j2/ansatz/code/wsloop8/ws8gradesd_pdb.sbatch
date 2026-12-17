#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=express_hpcalot
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=08:00:00
# Paderborn Otus H100 copy of ws8gradesd.sbatch: FN grade of the SEEDED stored state of round 4 (ws8_chain_sd.py, terms in $B/gseed/inputs/terms), array task j = chain j (seed 3101+j, X0_pair_j, M 256, burn 30, BLOCKS 260 default = 290 blocks with burn 30).
# usage (on Paderborn): sbatch --array=0-1 --job-name=ws8gsd --output=$B/runs/gseed/slurm-%A_%a.out ws8gradesd_pdb.sbatch ; env BLOCKS, WCHUNK (256).  Results $B/runs/gseed/grade/ST_j; synced back by ws8_pdb_watch.sh.
set -uo pipefail
J=${SLURM_ARRAY_TASK_ID:-0}; B=/scratch/hpc-prf-ppdmrg/hpcalot/wsloop8_r4; R=$B/runs/gseed; C=$B/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; SNAP=$B/code_snap
export WS_SD=$B/gseed/inputs/terms; PP=$WS_SD/t00.npz; D=$R/grade/ST_$J; mkdir -p $D $R/jaxcache
export WS_SNAP=$SNAP GFMC_M1_CODE=$SNAP/m1 G8_PROD8=$PP G8_PROD8_SHA=$(sha256sum $PP | cut -d' ' -f1) G8_CONSTS=$B/gseed/inputs/pp_consts.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=8 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "chain=$J job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $PP $WS_SD/a.npy $SNAP/ansatz/s3_grade.py $SNAP/ansatz/s3_lib.py $C/ws8_chain_sd.py; } >> $D/run_metadata.txt
cd $SNAP/ansatz; $PY $C/ws8_chain_sd.py $D --kind P0 --params $PP --consts $G8_CONSTS --X0 $B/gseed/inputs/X0_pair_$J.npy --M ${M:-256} --blocks ${BLOCKS:-260} --burn 30 --wchunk ${WCHUNK:-256} --seed $((3101 + J)) > $D/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=ST_$J rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/grade_done.txt; exit $rc
