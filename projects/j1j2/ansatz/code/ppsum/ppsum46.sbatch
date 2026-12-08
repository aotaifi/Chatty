#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --time=2-00:00:00
# 4x6 pair-product-sum copy test (ansatz/code/ppsum/ppsum46_*.py, run dir runs/j1j2/ppsum_4x6, README.md there).
# STEP=prep|fixed|grow|control (env); ROUNDS (fixed/grow, default 6), TMAX (control, default T0+2).
#  prep    (single task): 4x4 cross-check, start, known cases, benchmarks; then, on KNOWN PASS, it submits the timing pieces
#          'fixed' (ROUNDS=2) and 'control' (TMAX=1) as 3-task arrays (args from <step>_submit_args.txt).
#  fixed/grow/control (array of 3 tasks, --array=0-2): task i runs restarts i, i+3, ... of each round in parallel (file barrier).
# 2-day pieces: everything resumes from the run directory's files. A time guard stops the python GUARD_S seconds after the piece
# started (default 2 d - 40 min); task 0 then submits the next piece with the same args (CHAINED line, id appended to <step>_jobs.txt).
# A piece killed from outside (NODE_FAIL, workstation reboot) is resubmitted once by the watcher (ppsum46_watch.sh / rearm_watchers.sh).
# usage: tools/submit.sh R R/code/ppsum46.sbatch $(cat R/<step>_submit_args.txt)
#   args e.g. --export=ALL,STEP=fixed,ROUNDS=6 --array=0-2 -p th-ws,inter,cip -c 4 --hint=nomultithread --mem=6G --job-name=pps46_fixed --output=R/slurm/%x-%A_%a.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
STEP=${STEP:?prep, fixed, grow or control}; R=/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x6; CODE=$R/code; TOOLS=/project/theorie/a/A.Otaifi/tools
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
NT=${SLURM_CPUS_PER_TASK:-4}; TASK=${SLURM_ARRAY_TASK_ID:-0}; NTASKS=${SLURM_ARRAY_TASK_COUNT:-1}
export NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/dev/shm/numba_pps46_${SLURM_JOB_ID:-x}; mkdir -p $NUMBA_CACHE_DIR
T_START=$(date +%s); DEADLINE=$(( T_START + ${GUARD_S:-170400} ))
O=$R/${STEP}_t${TASK}.stdout
JOBID=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-x}}
{ echo "job=$JOBID task=$TASK/$NTASKS step=$STEP host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $CODE; sha256sum ppsum46_*.py ppsum_lib.py); } >> $R/run_metadata.txt
cd $CODE
guard=0
run() {   # run one python step under the piece's time guard; rc 124 = guard hit
  local left=$(( DEADLINE - $(date +%s) )); [ $left -gt 60 ] || { guard=1; return 124; }
  echo "== $(date -Is) $*" >> $O; timeout --signal=TERM $left python3 "$@" >> $O 2>&1; local rc=$?
  [ $rc -eq 124 ] && guard=1
  return $rc
}
submit_step() {   # submit_step STEP [extra sbatch args]: next piece / follow-up step, id appended to <step>_jobs.txt
  local s=$1; shift; local out id; out=$($TOOLS/submit.sh $R $CODE/ppsum46.sbatch "$@" $(cat $R/${s}_submit_args.txt) 2>&1); id=$(echo "$out" | grep -oE 'submitted [0-9]+' | awk '{print $2}')
  if [[ "$id" =~ ^[0-9]+$ ]]; then echo "$id" >> $R/${s}_jobs.txt; echo "$id"; else echo "submit of $s failed: $(echo "$out" | tail -2 | tr '\n' ' ')" >> $O; return 1; fi
}
rc=0
case $STEP in
  prep)
    { [ -f $R/cross4x4.done ] || { run ppsum46_cross4x4.py $R && touch $R/cross4x4.done; }; } \
    && { grep -q '^\[.*START DONE' $R/start.log 2>/dev/null || run ppsum46_start.py $R; } \
    && { grep -q '^KNOWN PASS' $R/known.log 2>/dev/null || run ppsum46_known.py $R; } \
    && grep -q '^KNOWN PASS' $R/known.log \
    && { [ -f $R/bench.json ] && grep -q lanczos $R/bench.json || run ppsum46_loop.py bench --out $R; } || rc=1
    if [ $rc -eq 0 ]; then
      for s in fixed control; do
        if [ -s $R/${s}_jobs.txt ]; then echo "$s already submitted: $(tail -1 $R/${s}_jobs.txt)" >> $O
        else id=$(submit_step $s) && echo "SUBMITTED $s $id" >> $O || rc=1; fi
      done
    fi ;;
  fixed|grow) run ppsum46_loop.py $STEP --out $R --rounds ${ROUNDS:-6} --task $TASK --ntasks $NTASKS || rc=$? ;;
  control) run ppsum46_loop.py control --out $R --task $TASK --ntasks $NTASKS ${TMAX:+--Tmax $TMAX} || rc=$? ;;
  *) echo "unknown STEP $STEP" >> $O; rc=2 ;;
esac
if [ $guard -eq 1 ]; then
  if [ $TASK -eq 0 ]; then id=$(submit_step $STEP --dependency=afterany:$JOBID) && echo "STEP $STEP CHAINED $id $(date -Is)" >> $O || echo "STEP $STEP CHAIN FAILED $(date -Is)" >> $O
  else echo "TASK $TASK STOPPED by time guard $(date -Is)" >> $O; fi
  rc=0
elif [ $rc -eq 3 ]; then echo "STEP $STEP DONE (DECIDABLE FAIL: stopped) $(date -Is)" >> $O; rc=0
elif [ $rc -eq 0 ]; then [ $TASK -eq 0 ] && echo "STEP $STEP DONE $(date -Is)" >> $O || echo "TASK $TASK DONE $(date -Is)" >> $O
else echo "STEP $STEP FAILED task $TASK rc=$rc $(date -Is)" >> $O; fi
rm -rf $NUMBA_CACHE_DIR
echo "job=$JOBID task=$TASK step=$STEP exit=$rc guard=$guard finished=$(date -Is)" >> $R/run_metadata.txt
exit $rc
