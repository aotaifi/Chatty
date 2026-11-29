#!/bin/bash
# usage: c6_ex1_watch.sh RUN DAT DELTA STALL_SEC POLL_SEC   (reads RUN/jobids.txt: lines "known ID" then "main ID")
# Known-case array first; main array depends afterok. FAILED known case (VERDICT_EX1 FAILED or non-COMPLETED known state) -> scancel main, finish FAILED.
RUN=$1; DAT=$2; DELTA=$3; STALL=$4; POLL=$5; FAKE=${6:-}
JF=${JF:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
KN=$(awk '$1=="known"{print $2}' $RUN/jobids.txt); MN=$(awk '$1=="main"{print $2}' $RUN/jobids.txt)
fin() { echo "$(date '+%F %T') watcher final state $1 job $2 ($3)" > $RUN/WATCHER_VERDICT.txt
  $JF --run $RUN --job $2 --state $1 --delta $DELTA --wake none >> $RUN/WATCHER_VERDICT.txt 2>&1; exit 0; }
st() { if [ -n "$FAKE" ]; then cat $FAKE/$1 2>/dev/null; return; fi; s=$(squeue -h -j $1 -o %T 2>/dev/null | sort | uniq -c | tr '\n' ' '); [ -n "$s" ] || s=$(sacct -j $1 -X -n -P -o State 2>/dev/null | sort | uniq -c | tr '\n' ' '); echo "$s"; }
miss=0
while true; do
  if grep -lE "VERDICT_EX1 FAILED" $RUN/logs/*.log 2>/dev/null | head -1 | grep -q .; then
     f=$(grep -hm1 "VERDICT_EX1 FAILED" $RUN/logs/*.log | cut -c1-200); [ -n "$FAKE" ] || scancel $MN $KN 2>/dev/null; fin FAILED $MN "$f"; fi
  ks=$(st $KN); ms=$(st $MN)
  case "$ks" in *FAILED*|*TIMEOUT*|*CANCELLED*|*OUT_OF_MEMORY*|*NODE_FAIL*) [ -n "$FAKE" ] || scancel $MN 2>/dev/null; fin FAILED $KN "known array: $ks";; esac
  case "$ms" in *FAILED*|*OUT_OF_MEMORY*|*NODE_FAIL*|*DependencyNeverSatisfied*) fin FAILED $MN "main array: $ms";; *TIMEOUT*) fin TIMEOUT $MN "main array: $ms";; *CANCELLED*) fin FAILED $MN "main array: $ms";; esac
  if [ -z "$ks$ms" ]; then miss=$((miss+1)); [ $miss -ge 3 ] && fin DISAPPEARED $MN "not in squeue/sacct"; else miss=0; fi
  n=$(grep -l "VERDICT_EX1 TASK_DONE" $RUN/logs/*.log 2>/dev/null | wc -l)
  if [ "$n" -ge 16 ]; then sleep 8; fin COMPLETED $MN "16 TASK_DONE lines"; fi
  case "$ms" in *COMPLETED*) [ $n -lt 16 ] && { sleep 8; n=$(grep -l "VERDICT_EX1 TASK_DONE" $RUN/logs/*.log | wc -l); [ $n -ge 16 ] && fin COMPLETED $MN "16 TASK_DONE" || fin FAILED $MN "main COMPLETED but only $n TASK_DONE"; };; esac
  if echo "$ks$ms" | grep -q RUNNING; then
    newest=$(find $RUN/logs $DAT -maxdepth 2 \( -name '*.log' -o -name '*.json' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
    [ -n "$newest" ] && [ $(( $(date +%s) - newest )) -gt $STALL ] && fin STALLED $MN "no log/json written for > ${STALL}s"
  fi
  sleep $POLL
done
