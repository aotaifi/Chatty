#!/bin/bash
# tol_watcher.sh ARRAYJOB RUNDIR : durable watcher for the c6_tol array (start with setsid). Logs RUNDIR/logs/tol_<task>.log, task 0-4.
# Fires on all five verdict lines, on any task FAILED line / failed final state, on disappearance (3 misses), and on a stall
# (a RUNNING task whose log is idle > STALL s, default 1200). Last step: job_finish.sh --wake none.
JOB=$1; RUN=$2; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; NT=${NT:-5}; LOGP=${LOGP:-tol}; OKP=${OKP:-'VERDICT_C6TOL_TASK DONE'}; BADP=${BADP:-'VERDICT_C6TOL_TASK FAILED'}
fin() { echo "$(date '+%F %T') watcher final state $1 job $JOB ($2)" > $RUN/WATCHER_VERDICT_$JOB.txt
  ${JOB_FINISH:-/project/theorie/a/A.Otaifi/tools/job_finish.sh} --run $RUN --job $JOB --state $1 --delta $DELTA --wake none >> $RUN/WATCHER_VERDICT_$JOB.txt 2>&1; exit 0; }
miss=0
while true; do
  n=0; for i in $(seq 0 $((NT-1))); do L=$RUN/logs/${LOGP}_$i.log; grep -q "$BADP" $L 2>/dev/null && fin FAILED "task $i: $(grep -m1 "$BADP" $L)"; grep -q "$OKP" $L 2>/dev/null && n=$((n+1)); done
  [ $n -eq $NT ] && fin COMPLETED "$NT/$NT verdict lines"
  sts=$(squeue -h -j $JOB -o %T 2>/dev/null | sort -u | tr '\n' ' ')
  if [ -z "$sts" ]; then sts=$(sacct -j $JOB -X -n -P -o State 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' ')
    [ -z "$sts" ] && { miss=$((miss+1)); [ $miss -ge 3 ] && fin DISAPPEARED "not in squeue/sacct"; }
    if [ -n "$sts" ]; then sleep 30; n=0; for i in $(seq 0 $((NT-1))); do grep -q "$OKP" $RUN/logs/${LOGP}_$i.log 2>/dev/null && n=$((n+1)); done
      [ $n -eq $NT ] && fin COMPLETED "$NT/$NT verdict lines"; case "$sts" in *TIMEOUT*) fin TIMEOUT "$sts";; *) fin FAILED "final states $sts, $n/$NT verdicts";; esac; fi
  else miss=0
    for i in $(seq 0 $((NT-1))); do L=$RUN/logs/${LOGP}_$i.log; [ -f $L ] && ! grep -q "$OKP" $L && [ $(( $(date +%s) - $(stat -c %Y $L) )) -gt ${STALL:-1200} ] && squeue -h -j ${JOB}_$i -o %T 2>/dev/null | grep -q RUNNING && fin STALLED "task $i log idle > ${STALL:-1200} s"; done
  fi
  sleep ${POLL:-120}
done
