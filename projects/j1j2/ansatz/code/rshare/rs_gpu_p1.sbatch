#!/bin/bash
#SBATCH --job-name=rs_p1_gpu
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --qos=express_hpcalot
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/hpc-prf-ppdmrg/hpcalot/rshare/slurm/%x-%j.out
# Paderborn H100: P1 (K4 and K5 points): per set numba Born sampling (CPU, venv_numba) then GPU rows (jax venv), 8 sets concurrent on the one GPU; C sets -> dirs -> A/B sets -> analyze.
set -uo pipefail
B=/scratch/hpc-prf-ppdmrg/hpcalot/rshare; PYJ=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; PYN=/scratch/hpc-prf-ppdmrg/hpcalot/venv_numba/bin/python
export RS_CODE=$B/ansatz_code RS_R0=$B/R0/ WS_SNAP=$B/code_snap GFMC_M1_CODE=$B/code_snap/m1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=$B/numba_cache PYTHONUNBUFFERED=1
export PYJ PYN
NPAIR=${NPAIR:-10}; NC=${NC:-40000}; NAB=${NAB:-20000}; STATES=${STATES:-"p1k4 p1k5"}; CODE=$RS_CODE/rshare; SAMPLE="--nchain 64 --burn 300 --space 4"; CHK=${CHK:-32}
mkdir -p $B/numba_cache
one() {  # state role j n out
  st=$1; r=$2; j=$3; n=$4; o=$5
  [ -f $o/sets/${r}_$j.npz ] && return 0
  [ -f $o/codes/${r}_$j.npz ] || $PYN $CODE/rs_p1_sample.py $st $r $j $o $n $SAMPLE > $o/logs/sample_${r}_$j.log 2>&1 || return 1
  $PYJ $CODE/rs_run.py $st $r $j $o $n > $o/logs/${r}_$j.log 2>&1
}
export -f one; export CODE SAMPLE
for st in $STATES; do
  o=$B/out/$st; mkdir -p $o/sets $o/logs; { echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; date -Is; } >> $o/run_metadata.txt
  seq 0 $((NPAIR-1)) | xargs -P 8 -I{} bash -c "one $st C {} $NC $o"
  $PYJ $CODE/rs_dirs.py $o > $o/logs/dirs.log 2>&1
  ( for j in $(seq 0 $((NPAIR-1))); do echo "A $j"; echo "B $j"; done ) | xargs -P 8 -L1 bash -c "one $st \$0 \$1 $NAB $o"
  echo "SETS DONE $(date -Is)" >> $o/run_metadata.txt
  $PYJ $CODE/rs_analyze.py $o --npair $NPAIR --blocks $B/data/blocks_p1.json > $o/logs/analyze.log 2>&1
  echo "ALL DONE $(date -Is)" >> $o/run_metadata.txt
done
