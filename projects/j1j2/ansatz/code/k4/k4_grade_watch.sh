#!/bin/bash
# k4_grade_watch.sh RUN JOBID [STALL_S] : durable watcher of the K4 arm-t array job.  Every 300 s: sacct states; stop rule (ws8_stopdiff.py --once, K4 vs psi_4, 3 sigma either way or sigma_D <= 2e-5, >= 2 complete chains each) -> scancel JOBID;
# STALL_S without a new line in any grade/*/ST_*/blocks.jsonl while a task is RUNNING -> scancel, STALLED.  Final: verdict file + tools/job_finish.sh --wake none.
R=$1; J=$2; STALL_S=${3:-5400}; POLL=${POLL:-300}; MAXWAIT_S=${MAXWAIT_S:-216000}
DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher_$J.log; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8
P4=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/grade_seed/grade
say() { echo "$(date -Is) $*" >> $LOG; }
T0=$(date +%s); last=$T0; prev=-1; fin=""; stopped=""
while [ -z "$fin" ]; do
  st=$(sacct -X -n -P -j $J -o State 2>/dev/null | sed 's/ .*//'); n=$(cat $R/grade/t/ST_*/blocks.jsonl 2>/dev/null | wc -l); say "job $J [$(echo $st | tr '\n' ' ')] blocks=$n"
  if [ -z "$stopped" ]; then /project/theorie/a/A.Otaifi/ai-env/bin/python $C/ws8_stopdiff.py $R/grade/t $P4 $R/STOP_t --once --tag k4 --minchains 2 --nsig 3.0 --floor 2e-5 >> $R/stopdiff_run.log 2>&1
    [ -e $R/STOP_t ] && { stopped=1; say "STOP: $(cat $R/STOP_t)"; scancel $J; say "scancel $J (stop rule)"; }; fi
  tot=0; live=0; run=0; bad=""
  for s in $st; do tot=$((tot+1)); case "$s" in COMPLETED) ;; RUNNING) live=$((live+1)); run=1;; PENDING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING) live=$((live+1));; CANCELLED*) [ -n "$stopped" ] || bad=$s;; *) bad=$s;; esac; done
  if [ $tot -eq 0 ]; then miss=$((miss+1)); [ ${miss:-0} -ge 30 ] && fin=DISAPPEARED
  elif [ -n "$bad" ]; then [ $live -gt 0 ] && { scancel $J; say "scancel $J"; }; [ "$bad" = TIMEOUT ] && fin=TIMEOUT || fin=FAILED
  elif [ $live -eq 0 ]; then [ -n "$stopped" ] && fin=COMPLETED_BY_STOP || fin=COMPLETED
  else [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }; [ $run -eq 0 ] && last=$(date +%s)
    [ $(( $(date +%s) - last )) -gt $STALL_S ] && { scancel $J; say "scancel $J (stall)"; fin=STALLED; }
    [ $(( $(date +%s) - T0 )) -gt $MAXWAIT_S ] && { scancel $J; fin=STALLED; }; fi
  [ -z "$fin" ] && sleep $POLL
done
/project/theorie/a/A.Otaifi/ai-env/bin/python $C/ws8_stopdiff.py $R/grade/t $P4 $R/STOP_t_final --once --tag k4 --minchains 2 >> $R/stopdiff_run.log 2>&1
echo "$fin job=$J" > $R/watcher_verdict_$J.txt; say "final $fin"
F=$fin; [ "$F" = COMPLETED_BY_STOP ] && F=COMPLETED
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $J --state $F --delta $DELTA --wake none >> $LOG 2>&1
