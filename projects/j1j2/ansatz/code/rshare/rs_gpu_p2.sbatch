#!/bin/bash
#SBATCH --job-name=rs_p2_gpu
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --qos=express_hpcalot
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/hpc-prf-ppdmrg/hpcalot/rshare/slurm/%x-%j.out
# Paderborn H100: all of P2 in one job: C sets -> dirs -> A/B sets -> analyze -> item 117.  env: NPAIR NC NAB (default 12 120000 60000)
set -uo pipefail
B=/scratch/hpc-prf-ppdmrg/hpcalot/rshare; C=$B/code; OUT=$B/out/p2; mkdir -p $OUT/sets $OUT/logs
PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
export RS_RBMPP=$C RS_P2PARAMS=$B/data/params_final.npz XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
NPAIR=${NPAIR:-12}; NC=${NC:-120000}; NAB=${NAB:-60000}; SA="--nchain 512 --burn 150 --space 2 --chunk 256"
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; date -Is; } > $OUT/run_metadata.txt
cd $C
for j in $(seq 0 $((NPAIR-1))); do [ -f $OUT/sets/C_$j.npz ] || $PY rs_run.py p2 C $j $OUT $NC $SA >> $OUT/logs/C_$j.log 2>&1; done
$PY rs_dirs.py $OUT > $OUT/logs/dirs.log 2>&1
for j in $(seq 0 $((NPAIR-1))); do for r in A B; do n=$NAB; [ -f $OUT/sets/${r}_$j.npz ] || $PY rs_run.py p2 $r $j $OUT $n $SA >> $OUT/logs/${r}_$j.log 2>&1; done; done
echo "SETS DONE $(date -Is)" >> $OUT/run_metadata.txt
$PY rs_analyze.py $OUT --npair $NPAIR --blocks $B/data/blocks_p2.json > $OUT/logs/analyze.log 2>&1
$PY rs_extra.py $OUT --npair $NPAIR > $OUT/logs/extra.log 2>&1
echo "ALL DONE $(date -Is)" >> $OUT/run_metadata.txt
