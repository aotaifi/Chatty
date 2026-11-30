#!/bin/bash
# usage: survive_watch.sh RUN JOBID DELTA STALL_SEC POLL_SEC [FAKEDIR]   final step: job_finish.sh --wake none
RUN=$1; J=$2; DELTA=$3; STALL=$4; POLL=$5; FAKE=${6:-}
JF=${JF:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
fin() { echo "$(date '+%F %T') watcher final state $1 job $J ($2)" > $RUN/WATCHER_VERDICT.txt
  $JF --run $RUN --job $J --state $1 --delta $DELTA --wake none >> $RUN/WATCHER_VERDICT.txt 2>&1; exit 0; }
st() { if [ -n "$FAKE" ]; then cat $FAKE/state 2>/dev/null; return; fi; s=$(squeue -h -j $J -o %T 2>/dev/null); [ -n "$s" ] || s=$(sacct -j $J -X -n -P -o State 2>/dev/null | head -1); echo "$s"; }
miss=0
while true; do
  s=$(st)
  case "$s" in
    COMPLETED*) if grep -q "VERDICT_SURVIVE DONE" $RUN/logs/*.log 2>/dev/null; then fin COMPLETED "run's own verdict line present"; else fin FAILED "COMPLETED without own verdict line"; fi;;
    TIMEOUT*) fin TIMEOUT "$s";; FAILED*|CANCELLED*|OUT_OF_MEMORY*|NODE_FAIL*) fin FAILED "$s";;
    RUNNING*) newest=$(find $RUN/logs -name '*.log' -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
              [ -n "$newest" ] && [ $(( $(date +%s) - newest )) -gt $STALL ] && fin STALLED "no log line for > ${STALL}s";;
    "") miss=$((miss+1)); [ $miss -ge 3 ] && fin DISAPPEARED "not in squeue/sacct";;
  esac
  [ -n "$s" ] && miss=0
  sleep $POLL
done
