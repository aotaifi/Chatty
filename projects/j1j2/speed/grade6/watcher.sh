#!/bin/bash
# usage: watcher.sh RUN JOBID  (setsid). RUN/<cpu|gpu>.log ends with 'exit <rc>'. Stall = log untouched > STALL s while RUNNING. env DELTA, POLL, STALL for tests.
RUN=$1; JOB=$2; LOG=$RUN/$(basename $RUN).log; OKP='^exit 0'; BADP='^exit [1-9]\|VERDICT_C6TOL_TASK FAILED\|Traceback'; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}
fin() { echo "$(date '+%F %T') watcher final state $1 job $JOB ($2)" > $RUN/WATCHER_VERDICT_$JOB.txt
  /project/theorie/a/A.Otaifi/tools/job_finish.sh --run $RUN --job $JOB --state $1 --delta $DELTA --wake none >> $RUN/WATCHER_VERDICT_$JOB.txt 2>&1; exit 0; }
miss=0
while true; do
  grep -q "$OKP" $LOG 2>/dev/null && fin COMPLETED "verdict line"
  grep -q "$BADP" $LOG 2>/dev/null && fin FAILED "$(grep -m1 "$BADP" $LOG)"
  st=$(squeue -h -j $JOB -o %T 2>/dev/null | head -1); [ -n "$st" ] || st=$(sacct -j $JOB -X -n -P -o State 2>/dev/null | head -1 | awk '{print $1}')
  case "$st" in
    RUNNING|COMPLETING) miss=0; [ $(( $(date +%s) - $(stat -c %Y $LOG 2>/dev/null || echo 0) )) -gt ${STALL:-900} ] && fin STALLED "log idle";;
    PENDING|CONFIGURING) miss=0;;
    COMPLETED) sleep 30; grep -q "$OKP" $LOG && fin COMPLETED verdict; fin FAILED "COMPLETED without verdict";;
    TIMEOUT) fin TIMEOUT "job TIMEOUT";;
    "") miss=$((miss+1)); [ $miss -ge 3 ] && fin DISAPPEARED "not in squeue/sacct";;
    *) fin FAILED "state $st";;
  esac
  sleep ${POLL:-60}
done
