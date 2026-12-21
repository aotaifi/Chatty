#!/bin/bash
# k4_watch.sh RUN JOB STALL_S : durable watcher (setsid nohup) of one local Slurm GPU job writing RUN/<sub>/*/blocks.jsonl.  Poll 60 s: sacct state; STALL_S s with a RUNNING job and no new
# line in any blocks.jsonl under RUN -> scancel, STALLED.  Final: verdict file + tools/job_finish.sh --wake none.
R=$1; J=$2; STALL_S=${3:-3600}; POLL=${POLL:-60}; MAXWAIT_S=${MAXWAIT_S:-14400}
DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher_$J.log
say() { echo "$(date -Is) $*" >> $LOG; }
T0=$(date +%s); last=$T0; prev=-1; fin=""
while [ -z "$fin" ]; do
  st=$(sacct -X -n -P -j $J -o State 2>/dev/null | head -1 | sed 's/ .*//')
  n=$(cat $R/*/*/*/blocks.jsonl $R/*/*/blocks.jsonl 2>/dev/null | wc -l); say "job $J [$st] blocks=$n"
  case "$st" in
    COMPLETED) fin=COMPLETED;;
    RUNNING) [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }
             [ $(( $(date +%s) - last )) -gt $STALL_S ] && { scancel $J; say "scancel $J (stall)"; fin=STALLED; };;
    PENDING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED) last=$(date +%s);;
    TIMEOUT) fin=TIMEOUT;;
    "") miss=$((miss+1)); [ ${miss:-0} -ge 30 ] && fin=DISAPPEARED;;
    *) fin=FAILED;;
  esac
  [ $(( $(date +%s) - T0 )) -gt $MAXWAIT_S ] && [ -z "$fin" ] && { scancel $J 2>/dev/null; fin=STALLED; }
  [ -z "$fin" ] && sleep $POLL
done
echo "$fin job=$J" > $R/watcher_verdict_$J.txt; say "final $fin"
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $J --state $fin --delta $DELTA --wake none >> $LOG 2>&1
