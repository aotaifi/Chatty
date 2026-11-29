#!/bin/bash
# si_watcher.sh JOBID RUNDIR LOGPATH OKPATTERN BADPATTERN : durable watcher for one c6_si job (start with setsid; copy of c6_trunc/watcher.sh).
# Fires on the verdict line (OK/BAD), on Slurm COMPLETED without a verdict, TIMEOUT, any other final state (CANCELLED by a failed dependency
# included), disappearance (3 misses), and on a stall: log untouched > STALL s (default 2400 s, above the ~25 min silent round_map-style steps;
# the c6_si chain has no proj step) while RUNNING. Last step: job_finish.sh --wake none (subagent owner).
JOB=$1; RUN=$2; LOG=$3; OKP=$4; BADP=$5; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}
fin() { echo "$(date '+%F %T') watcher final state $1 job $JOB ($2)" > $RUN/WATCHER_VERDICT_$JOB.txt
  ${JOB_FINISH:-/project/theorie/a/A.Otaifi/tools/job_finish.sh} --run $RUN --job $JOB --state $1 --delta $DELTA --wake none >> $RUN/WATCHER_VERDICT_$JOB.txt 2>&1; exit 0; }
miss=0
while true; do
  grep -q "$OKP" $LOG 2>/dev/null && fin COMPLETED "verdict line"
  grep -q "$BADP" $LOG 2>/dev/null && fin FAILED "$(grep -m1 "$BADP" $LOG)"
  st=$(squeue -h -j $JOB -o %T 2>/dev/null | head -1); [ -n "$st" ] || st=$(sacct -j $JOB -X -n -P -o State 2>/dev/null | head -1 | awk '{print $1}')
  case "$st" in
    RUNNING|COMPLETING) miss=0; [ $(( $(date +%s) - $(stat -c %Y $LOG 2>/dev/null || echo 0) )) -gt ${STALL:-2400} ] && fin STALLED "log idle > ${STALL:-2400} s";;
    PENDING|CONFIGURING) miss=0;;
    COMPLETED) sleep 30; grep -q "$OKP" $LOG && fin COMPLETED verdict; fin FAILED "COMPLETED without verdict";;
    TIMEOUT) fin TIMEOUT "job TIMEOUT";;
    "") miss=$((miss+1)); [ $miss -ge 3 ] && fin DISAPPEARED "not in squeue/sacct";;
    *) fin FAILED "state $st";;
  esac
  sleep ${POLL:-120}
done
