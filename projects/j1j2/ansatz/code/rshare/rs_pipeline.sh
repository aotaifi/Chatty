#!/bin/bash
# rs_pipeline.sh: whole reachable-share measurement of ONE state inside one job (resumable: finished sets are skipped).
# env: STATE (p2|p1k4|p1k5|k1a|k1b)  OUT (result dir)  NPAIR  NC (rows per C set)  NAB (rows per A/B set)  NPROC (parallel single-core tasks)  EXTRA (args for rs_run.py)  BLOCKS (optional json)
# stage 1: C sets (full S);  rs_dirs.py: planted directions from the pooled C;  stage 2: A and B sets (with planted-direction products);  rs_analyze.py.
set -uo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/rshare
PYAI=/project/theorie/a/A.Otaifi/ai-env/bin/python; PYJX=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/reachable_share/numba_cache_$STATE
mkdir -p $OUT/sets $OUT/logs $NUMBA_CACHE_DIR
task() {   # role j n
  role=$1; j=$2; n=$3
  [ -f $OUT/sets/${role}_$j.npz ] && return 0
  case $STATE in
    p1k4|p1k5) [ -f $OUT/codes/${role}_$j.npz ] || $PYAI $C/rs_p1_sample.py $STATE $role $j $OUT $n $SAMPLE > $OUT/logs/sample_${role}_$j.log 2>&1 || return 1 ;;
  esac
  $PYJX $C/rs_run.py $STATE $role $j $OUT $n $EXTRA > $OUT/logs/${role}_$j.log 2>&1
}
export -f task; export STATE OUT C PYAI PYJX EXTRA SAMPLE
echo "$(date -Is) PIPELINE start $STATE npair=$NPAIR NC=$NC NAB=$NAB nproc=$NPROC" | tee -a $OUT/pipeline.log
seq 0 $((NPAIR-1)) | xargs -P $NPROC -I{} bash -c "task C {} $NC" ; echo "$(date -Is) stage1 done" | tee -a $OUT/pipeline.log
ls $OUT/sets/C_*.npz | wc -l | tee -a $OUT/pipeline.log
[ -f $OUT/dirs.npz ] || $PYAI $C/rs_dirs.py $OUT > $OUT/logs/dirs.log 2>&1; cat $OUT/logs/dirs.log | tee -a $OUT/pipeline.log
(seq 0 $((NPAIR-1)) | sed 's/^/A /'; seq 0 $((NPAIR-1)) | sed 's/^/B /') | xargs -P $NPROC -L1 bash -c "task \$0 \$1 $NAB"; echo "$(date -Is) stage2 done" | tee -a $OUT/pipeline.log
ls $OUT/sets/*.npz | wc -l | tee -a $OUT/pipeline.log
export OMP_NUM_THREADS=$NPROC OPENBLAS_NUM_THREADS=$NPROC MKL_NUM_THREADS=$NPROC
$PYAI $C/rs_analyze.py $OUT --npair $NPAIR ${BLOCKS:+--blocks $BLOCKS} > $OUT/logs/analyze.log 2>&1; tail -n 40 $OUT/logs/analyze.log | tee -a $OUT/pipeline.log
echo "$(date -Is) PIPELINE done $STATE" | tee -a $OUT/pipeline.log
