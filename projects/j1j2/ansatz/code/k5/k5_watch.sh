#!/bin/bash
# k5_watch.sh RUN JOBID PROGRESS_GLOB [STALL_S] [STOPCMD] : durable watcher of one K5 job (array ok).  Every POLL s: sacct states; STALL_S without any file matching PROGRESS_GLOB modified while a task RUNs -> scancel JOBID (own id), STALLED;
# optional STOPCMD (shell; exit 0 and creates $RUN/STOP_$JOBID when the stop rule fires) -> scancel JOBID.  Final: watcher_verdict_JOBID.txt + tools/job_finish.sh --wake none.
R=$1; J=$2; GL=$3; STALL_S=${4:-5400}; STOPCMD=${5:-}; POLL=${POLL:-120}; MAXWAIT_S=${MAXWAIT_S:-259200}
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; LOG=$R/watcher_$J.log; say() { echo "$(date -Is) $*" >> $LOG; }
T0=$(date +%s); last=$T0; fin=""; stopped=""; miss=0
while [ -z "$fin" ]; do
  st=$(sacct -X -n -P -j $J -o State 2>/dev/null | sed 's/ .*//'); newest=$(find $GL -maxdepth 0 -newermt "@$last" 2>/dev/null | wc -l); say "job $J [$(echo $st | tr '\n' ' ')] progress_files_updated=$newest"
  if [ -n "$STOPCMD" ] && [ -z "$stopped" ]; then bash -c "$STOPCMD" >> $R/stop_run.log 2>&1; [ -e $R/STOP_$J ] && { stopped=1; say "STOP: $(cat $R/STOP_$J)"; scancel $J; say "scancel $J (stop rule)"; }; fi
  tot=0; live=0; run=0; bad=""
  for s in $st; do tot=$((tot+1)); case "$s" in COMPLETED) ;; RUNNING) live=$((live+1)); run=1;; PENDING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING) live=$((live+1));; CANCELLED*) [ -n "$stopped" ] || bad=$s;; *) bad=$s;; esac; done
  if [ $tot -eq 0 ]; then miss=$((miss+1)); [ $miss -ge 30 ] && fin=DISAPPEARED
  elif [ -n "$bad" ]; then [ $live -gt 0 ] && { scancel $J; say "scancel $J"; }; [ "$bad" = TIMEOUT ] && fin=TIMEOUT || fin=FAILED
  elif [ $live -eq 0 ]; then [ -n "$stopped" ] && fin=COMPLETED_BY_STOP || fin=COMPLETED
  else
    if [ $run -eq 0 ]; then last=$(date +%s); else
      m=$(ls -t $GL 2>/dev/null | head -1); [ -n "$m" ] && mt=$(stat -c %Y "$m") || mt=0; [ $mt -gt $last ] && last=$mt; fi
    [ $(( $(date +%s) - last )) -gt $STALL_S ] && { scancel $J; say "scancel $J (stall)"; fin=STALLED; }
    [ $(( $(date +%s) - T0 )) -gt $MAXWAIT_S ] && { scancel $J; fin=STALLED; }
  fi
  [ -z "$fin" ] && sleep $POLL
done
echo "$fin job=$J" > $R/watcher_verdict_$J.txt; say "final $fin"
F=$fin; [ "$F" = COMPLETED_BY_STOP ] && F=COMPLETED
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $J --state $F --delta $DELTA --wake none >> $LOG 2>&1
