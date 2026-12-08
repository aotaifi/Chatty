#!/bin/bash
# Durable watcher of the E_L[M0] pass (bad-sign start step 1; one array job, launcher s3m_m0_cpu.sbatch), cluster-jobs skill. Adapted from chain_watch_t2cpu.sh.
# usage: chain_watch_m0.sh RUN "JOB" DELTA   (env for tests: FIN, SBATCH, SQUEUE, POLL, STALL, NPARTS, MERGE_CMD)
# Each poll: (1) parts finished = distinct 'RECHECK_END part=N rc=0' in RUN/targets2_done.txt; all NPARTS -> merge (MERGE_CMD) -> COMPLETED -> job_finish.sh.
# (2) a part whose pass ended 'TARGETS_PASS_END part=N rc=124' (MAXSEC, resumable from progress.json) is resubmitted once per occurrence (max 4 per part) with the launcher of its batch.
# (3) any other nonzero rc in TARGETS_PASS_END / RECHECK_END -> FAILED.  (4) tasks RUNNING but no targets.log/slurm out touched for STALL s -> STALLED.
# (5) queue empty, parts missing, 3 polls in a row -> DISAPPEARED (the lead resubmits the missing parts).  Verdict file RUN/watcher_verdict.txt, then job_finish.sh --wake none.
RUN=$1; JOBS=($2); DELTA=$3; POLL=${POLL:-120}; STALL=${STALL:-2400}; NPARTS=${NPARTS:?NPARTS}; PART=${PART:?PART (rows per part, as at submission)}
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor
FIN=${FIN:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}; SBATCH=${SBATCH:-sbatch}; SQUEUE=${SQUEUE:-squeue}
source /scratch/a/A.Otaifi/ansatz_runs/pfaffian_v/cpu/env.sh; export PYTHONPATH=
MERGE_CMD=${MERGE_CMD:-"$PY -I $RUN/code/s3m_m0_consts.py $RUN/parts $RUN/consts --rows_idx $RUN/inputs/rows_m0.npz --nparts $NPARTS"}
DONE=$RUN/m0_done.txt; LOG=$RUN/watcher_log.txt; RESUMED=$RUN/resumed.txt; touch $RESUMED
echo $$ > $RUN/watcher_pid.txt; echo "$(date -Is) chain watcher armed pid $$ jobs ${JOBS[*]} parts $NPARTS stall $STALL poll $POLL" >> $LOG
fin() { S=$1; echo "$(date -Is) $S jobs ${JOBS[*]} $2" > $RUN/watcher_verdict.txt; echo "$(date -Is) verdict $S $2" >> $LOG; $FIN --run $RUN --job ${JOBS[0]} --state $S --delta $DELTA --wake none; exit 0; }
empty=0
while true; do
  sleep $POLL
  nok=$(grep -o 'RECHECK_END part=[0-9]* rc=0' $DONE 2>/dev/null | sort -u | wc -l)
  bad=$(grep -E '(TARGETS_PASS_END|RECHECK_END) part=[0-9]+ rc=' $DONE 2>/dev/null | grep -vE 'rc=(0|124)( |$)' | head -1)
  [ -n "$bad" ] && fin FAILED "part ended with a bad rc: $bad"
  if [ "$nok" -ge "$NPARTS" ]; then
    eval "$MERGE_CMD" > $RUN/post.log 2>&1; grep -q 'S3M_M0_CONSTS OK' $RUN/post.log && fin COMPLETED "all $NPARTS parts, merged: $(grep 'S3M_M0_CONSTS OK' $RUN/post.log | cut -c1-300)" || fin FAILED "merge did not report OK, see post.log"
  fi
  # resume the parts that hit MAXSEC (rc=124) and have no rc=0 recheck yet
  for p in $(grep -oE 'TARGETS_PASS_END part=[0-9]+ rc=124' $DONE 2>/dev/null | grep -oE 'part=[0-9]+' | cut -d= -f2 | sort -un); do
    grep -q "RECHECK_END part=$p rc=0" $DONE && continue
    ends=$(grep -cE "TARGETS_PASS_END part=$p rc=124" $DONE); have=$(grep -c "^part $p " $RESUMED)
    [ "$have" -ge "$ends" ] && continue
    [ "$ends" -gt 4 ] && fin FAILED "part $p hit MAXSEC $ends times"
    L=$RUN/code/s3m_m0_cpu.sbatch; T=$p
    out=$($SBATCH --parsable --chdir $RUN --export=ALL,PART=$PART --array=$T $L 2>&1); echo "part $p resumed $(date -Is) -> $out" >> $RESUMED; echo "$(date -Is) resubmitted part $p ($L task $T): $out" >> $LOG
    echo "$(date '+%Y-%m-%d %H:%M') $out $L --array=$T (resume of part $p after MAXSEC)" >> $RUN/JOB_IDS.txt
  done
  nrun=0; nq=0; for j in ${JOBS[*]} $(grep -oE '> [0-9]+' $RESUMED | grep -oE '[0-9]+'); do
    r=$($SQUEUE -h -j $j -t R 2>/dev/null | wc -l); q=$($SQUEUE -h -j $j 2>/dev/null | wc -l); nrun=$((nrun+r)); nq=$((nq+q)); done
  echo "$(date -Is) parts_ok $nok/$NPARTS running $nrun queued_total $nq" >> $LOG
  if [ "$nrun" -gt 0 ]; then
    empty=0; hb=$(find -L $RUN/parts -type f \( -name 'targets.log' -o -name 'slurm*.out' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1); age=$(( $(date +%s) - ${hb:-$(date +%s)} ))
    [ $age -gt $STALL ] && fin STALLED "no log touched for ${age}s with $nrun tasks running"
  elif [ "$nq" -eq 0 ]; then
    empty=$((empty+1)); [ $empty -ge 3 ] && fin DISAPPEARED "queue empty, $nok/$NPARTS parts done"
  else empty=0; fi
done
