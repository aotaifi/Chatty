#!/bin/bash
# ws8_pdb_watch.sh RUN JOB REMOTE_RUN GRADE_B STALL_S : durable watcher (start with setsid nohup) of a Paderborn array job whose chains write REMOTE_RUN/grade/ST_j (ws8gradesd_pdb.sbatch).
# Every POLL s (default 300): sacct over ssh (login4 override, VPN needed; an ssh failure only skips the poll), rsync REMOTE_RUN/{grade,grade_done.txt} -> RUN, ws8_stopdiff.py --once of RUN/grade (arm A) against GRADE_B (arm B, psi_3 chains);
# STOP -> ssh scancel JOB (verdict COMPLETED_BY_STOP).  RUNNING with no new block line in any ST_*/blocks.jsonl for STALL_S -> scancel, STALLED.  All COMPLETED -> COMPLETED; any FAILED/TIMEOUT/... -> FAILED/TIMEOUT (rest cancelled).  Then tools/job_finish.sh --wake none.
R=$1; J=$2; RR=$3; GB=$4; STALL_S=${5:-5400}; POLL=${POLL:-300}; MAXWAIT_S=${MAXWAIT_S:-259200}; NSIG=${NSIG:-3.0}; MINCH=${MINCH:-2}
DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher_$J.log; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8
E="ssh -o BatchMode=yes -o ConnectTimeout=20 -o HostName=login4"; SL='export PATH=/opt/software/slurm/25.11.8-1/bin:$PATH'
say() { echo "$(date -Is) $*" >> $LOG; }
T0=$(date +%s); last=$T0; prev=-1; fin=""; stopped=""; miss=0
while [ -z "$fin" ]; do
  st=$($E paderborn "$SL; sacct -X -n -P -j $J -o State" 2>/dev/null | sed 's/ .*//'); rc=$?
  rsync -a -e "$E" --exclude jaxcache paderborn:$RR/grade paderborn:$RR/grade_done.txt $R/ >/dev/null 2>&1
  n=$(cat $R/grade/ST_*/blocks.jsonl 2>/dev/null | wc -l); say "job $J [$(echo $st | tr '\n' ' ')] blocks=$n"
  if [ -z "$stopped" ]; then /project/theorie/a/A.Otaifi/ai-env/bin/python $C/ws8_stopdiff.py $R/grade $GB $R/STOP --once --tag seed --minchains $MINCH --nsig $NSIG >> $R/stopdiff_run.log 2>&1
    [ -e $R/STOP ] && { stopped=1; say "STOP: $(cat $R/STOP)"; $E paderborn "$SL; scancel $J" >/dev/null 2>&1; say "scancel $J (stop rule)"; }; fi
  tot=0; live=0; run=0; done_=0; bad=""
  for s in $st; do tot=$((tot+1)); case "$s" in
    COMPLETED) done_=$((done_+1));; RUNNING) live=$((live+1)); run=1;; PENDING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING) live=$((live+1));; CANCELLED*) [ -n "$stopped" ] || bad=$s;; *) bad=$s;; esac; done
  if [ $tot -eq 0 ]; then miss=$((miss+1)); [ $miss -ge 30 ] && fin=DISAPPEARED
  else miss=0
    if [ -n "$bad" ]; then [ $live -gt 0 ] && { $E paderborn "$SL; scancel $J" >/dev/null 2>&1; say "scancel $J"; }; [ "$bad" = TIMEOUT ] && fin=TIMEOUT || fin=FAILED
    elif [ $live -eq 0 ]; then fin=COMPLETED
    else [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }; [ $run -eq 0 ] && last=$(date +%s)
      [ $(( $(date +%s) - last )) -gt $STALL_S ] && { $E paderborn "$SL; scancel $J" >/dev/null 2>&1; say "scancel $J (stall)"; fin=STALLED; }
      [ $(( $(date +%s) - T0 )) -gt $MAXWAIT_S ] && fin=STALLED; fi; fi
  [ -z "$fin" ] && sleep $POLL
done
# final sync and one last stop-rule look
rsync -a -e "$E" --exclude jaxcache paderborn:$RR/grade paderborn:$RR/grade_done.txt $R/ >/dev/null 2>&1
/project/theorie/a/A.Otaifi/ai-env/bin/python $C/ws8_stopdiff.py $R/grade $GB $R/STOP_final --once --tag seed --minchains $MINCH --nsig $NSIG >> $R/stopdiff_run.log 2>&1
echo "$fin job=$J" > $R/watcher_verdict_$J.txt; say "final $fin"
[ -n "${NOFINISH:-}" ] && { echo "BRANCH $fin"; exit 0; }
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $J --state $fin --delta $DELTA --wake none >> $LOG 2>&1
