#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_high_gpu_h100
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=06:00:00
# Paderborn Otus H100 grade chains of round 4 (seeded: ws8_chain_sd.py, terms in $B/$ARM/inputs/terms; plain: ws8_chain.py, params $B/$ARM/inputs/params.npz).  env ARM, SD (1 seeded / 0 plain), BLOCKS (260 -> 290 blocks with burn 30), WCHUNK (256).
# usage on Paderborn: sbatch --array=9-11 --export=ALL,ARM=gnull,SD=1 --job-name=ws8gn --output=$B/runs/gnull/slurm-%A_%a.out ws8gradeX_pdb.sbatch.  Results $B/runs/$ARM/grade/ST_j (synced back by ws8_pdb_watch.sh).
set -uo pipefail
J=${SLURM_ARRAY_TASK_ID:-0}; B=/scratch/hpc-prf-ppdmrg/hpcalot/wsloop8_r4; ARM=${ARM:?}; R=$B/runs/$ARM; C=$B/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; SNAP=$B/code_snap
if [ "${SD:-1}" = 1 ]; then export WS_SD=$B/$ARM/inputs/terms; PP=$WS_SD/t00.npz; CH=$C/ws8_chain_sd.py; else PP=$B/$ARM/inputs/params.npz; CH=$C/ws8_chain.py; fi
D=$R/grade/ST_$J; mkdir -p $D $R/jaxcache
export WS_SNAP=$SNAP GFMC_M1_CODE=$SNAP/m1 G8_PROD8=$PP G8_PROD8_SHA=$(sha256sum $PP | cut -d' ' -f1) G8_CONSTS=$B/$ARM/inputs/pp_consts.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=8 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "chain=$J job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $PP $SNAP/ansatz/s3_grade.py $SNAP/ansatz/s3_lib.py $CH; } >> $D/run_metadata.txt
cd $SNAP/ansatz; $PY $CH $D --kind P0 --params $PP --consts $G8_CONSTS --X0 $B/$ARM/inputs/X0_pair_$J.npy --M ${M:-256} --blocks ${BLOCKS:-260} --burn 30 --wchunk ${WCHUNK:-256} --seed $((3101 + J)) > $D/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=ST_$J rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/grade_done.txt; exit $rc
