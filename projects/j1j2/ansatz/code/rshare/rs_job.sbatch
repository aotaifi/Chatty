#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=12:00:00
# Generic reachable-share job.  usage: tools/submit.sh RUN rs_job.sbatch --partition=.. -c N --mem=.. --time=.. --array=.. --job-name=.. --output=RUN/slurm/%x-%A_%a.out --export=ALL,MODE=C|AB|DIRS|ANALYZE,STATE=..,OUT=..,NPAIR=..,N=..,EXTRA=..,SAMPLE=..,BLOCKS=..
# MODE C: array task j = C set j;  AB: array task t < NPAIR -> A_t, else B_(t-NPAIR);  DIRS: rs_dirs.py;  ANALYZE: rs_analyze.py.  Finished sets are skipped (resumable).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/rshare
PYAI=/project/theorie/a/A.Otaifi/ai-env/bin/python; PYJX=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} NUMBA_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/reachable_share/numba_cache_$STATE
EXTRA=${EXTRA//:/ }; SAMPLE=${SAMPLE//:/ }   # args are passed colon-separated (no spaces/commas in --export)
mkdir -p $OUT/sets $OUT/logs $NUMBA_CACHE_DIR; echo "job=${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0} host=$(hostname) $(date -Is) mode=$MODE state=$STATE" >> $OUT/run_metadata.txt
if [ $MODE = DIRS ]; then $PYAI $C/rs_dirs.py $OUT > $OUT/logs/dirs.log 2>&1; exit $?; fi
if [ $MODE = ANALYZE ]; then $PYAI $C/rs_analyze.py $OUT --npair $NPAIR ${BLOCKS:+--blocks $BLOCKS} > $OUT/logs/analyze.log 2>&1; rc=$?; echo "ANALYZE EXIT $rc" >> $OUT/logs/analyze.log; exit $rc; fi
t=${SLURM_ARRAY_TASK_ID:-0}
if [ $MODE = C ]; then role=C; j=$t; n=$NC; else n=$NAB; if [ $t -lt $NPAIR ]; then role=A; j=$t; else role=B; j=$((t-NPAIR)); fi; fi
[ -f $OUT/sets/${role}_$j.npz ] && { echo "set exists"; exit 0; }
case $STATE in
  p1k4|p1k5) [ -f $OUT/codes/${role}_$j.npz ] || $PYAI $C/rs_p1_sample.py $STATE $role $j $OUT $n $SAMPLE > $OUT/logs/sample_${role}_$j.log 2>&1 || exit 1 ;;
esac
PYR=$PYJX; case $STATE in k1a|k1b) PYR=$PYAI;; esac
$PYR $C/rs_run.py $STATE $role $j $OUT $n $EXTRA > $OUT/logs/${role}_$j.log 2>&1; rc=$?
echo "SET ${role}_$j EXIT $rc" >> $OUT/logs/${role}_$j.log; exit $rc
