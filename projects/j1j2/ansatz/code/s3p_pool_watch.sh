#!/bin/bash
# durable watcher for one Slurm ARRAY job.  usage: watch.sh JOBID RUND NTASKS [DELTA]     (FAKE_STATES="RUNNING COMPLETED" for a dry test: prints BRANCH)
J=$1; D=$2; NT=$3; DELTA=${4:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$D/watcher.log
last=$(date +%s); prev=-1; miss=0; fake=($FAKE_STATES); i=0
while true; do
  if [ -n "${FAKE_STATES:-}" ]; then st=${fake[$i]:-}; i=$((i+1)); n=${FAKE_N:-$i}; sleep ${FAKE_SLEEP:-0}; else
    st=$(sacct -X -n -P -j $J -o State 2>/dev/null | sort | uniq -c | awk '{printf "%s%s=%s", (NR>1?",":""), $2, $1}')
    n=$(cat $D/task_*.log $D/raw/out_*.npz.log 2>/dev/null | wc -l); fi
  echo "$(date -Is) states=$st lines=$n" >> $LOG
  if [ -z "$st" ]; then miss=$((miss+1)); [ $miss -ge 10 ] && { fin=DISAPPEARED; break; }; else miss=0; fi
  act=$(echo "$st" | grep -cE "RUNNING|PENDING|COMPLETING|CONFIGURING")
  if [ "$act" = 0 ] && [ -n "$st" ]; then
    if echo "$st" | grep -qE "TIMEOUT"; then fin=TIMEOUT; elif echo "$st" | grep -qE "FAILED|CANCELLED|OUT_OF_MEMORY|NODE_FAIL"; then fin=FAILED; else fin=COMPLETED; fi; break; fi
  if echo "$st" | grep -q RUNNING; then [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }; [ $(( $(date +%s) - last )) -gt ${STALL_S:-2400} ] && { fin=STALLED; break; }; fi
  [ -n "${FAKE_STATES:-}" ] && [ $i -gt ${#fake[@]} ] && { fin=DISAPPEARED; break; }
  [ -n "${FAKE_STATES:-}" ] || sleep 120
done
echo "$(date -Is) final=$fin" >> $LOG
if [ -n "${FAKE_STATES:-}" ]; then echo "BRANCH $fin"; exit 0; fi
nd=$(grep -l "\[pool_x\] done" $D/raw/out_*.npz.log 2>/dev/null | wc -l)                       # keys on the run's own verdict line
if [ $fin = COMPLETED ] && [ "$nd" -lt "$NT" ]; then fin=FAILED; fi
echo "$fin done_lines=$nd/$NT" > $D/watcher_verdict.txt
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $D --job $J --state $fin --delta $DELTA --wake none >> $LOG 2>&1
