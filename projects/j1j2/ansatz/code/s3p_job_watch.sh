#!/bin/bash
# durable watcher for one Slurm job or array: s3p_job_watch.sh JOBID RUNDIR DONE_PATTERN_FILE_GLOB DONE_STRING NTASKS  (verdict key = DONE_STRING counted in files matching the glob; FAKE_STATES for tests)
J=$1; D=$2; GL=$3; KEY=$4; NT=$5; DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; LOG=$D/watcher.log; miss=0; fake=($FAKE_STATES); i=0; last=$(date +%s); prev=-1
while true; do
  if [ -n "${FAKE_STATES:-}" ]; then st=${fake[$i]:-}; i=$((i+1)); n=${FAKE_N:-$i}; else st=$(sacct -X -n -P -j $J -o State 2>/dev/null | sort | uniq -c | awk '{printf "%s%s=%s", (NR>1?",":""), $2, $1}'); n=$(cat $GL 2>/dev/null | grep -c PROGRESS); fi
  echo "$(date -Is) states=$st lines=$n" >> $LOG
  if [ -z "$st" ]; then miss=$((miss+1)); [ $miss -ge 10 ] && { fin=DISAPPEARED; break; }; else miss=0; fi
  act=$(echo "$st" | grep -cE "RUNNING|PENDING|COMPLETING|CONFIGURING")
  if [ "$act" = 0 ] && [ -n "$st" ]; then if echo "$st" | grep -q TIMEOUT; then fin=TIMEOUT; elif echo "$st" | grep -qE "FAILED|CANCELLED|OUT_OF_MEMORY|NODE_FAIL"; then fin=FAILED; else fin=COMPLETED; fi; break; fi
  if echo "$st" | grep -q RUNNING; then [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }; [ $(( $(date +%s) - last )) -gt ${STALL_S:-5400} ] && { fin=STALLED; break; }; fi
  [ -n "${FAKE_STATES:-}" ] && [ $i -gt ${#fake[@]} ] && { fin=DISAPPEARED; break; }
  [ -n "${FAKE_STATES:-}" ] || sleep 120
done
echo "$(date -Is) final=$fin" >> $LOG
[ -n "${FAKE_STATES:-}" ] && { echo "BRANCH $fin"; exit 0; }
nd=$(cat $GL 2>/dev/null | grep -c "$KEY"); [ $fin = COMPLETED ] && [ "$nd" -lt "$NT" ] && fin=FAILED
echo "$fin done_lines=$nd/$NT" > $D/watcher_verdict.txt
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $D --job $J --state $fin --delta $DELTA --wake none >> $LOG 2>&1
