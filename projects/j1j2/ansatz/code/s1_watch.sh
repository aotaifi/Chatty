#!/bin/bash
# durable watcher for ONE Slurm job. usage: s1_watch.sh JOBID RUNDIR LOGFILE DONE_PATTERN [DELTA]    env STALL_S (default 1200), POLL_S (60), FAKE_STATES="RUNNING COMPLETED" FAKE_MTIME_SEQ="1 2 2" (dry test: prints BRANCH)
# stall = LOGFILE (PROGRESS lines) not modified for STALL_S seconds while the job RUNS; verdict keyed on DONE_PATTERN in LOGFILE (the run's own verdict line), not on the exit code.
# last step: job_finish.sh (needs RUNDIR/ANALYSIS_BRIEF.md), --wake none (the owner waits on its VERDICT line in delta_today.md).
J=$1; D=$2; LOGF=$3; PAT=$4; DELTA=${5:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; WL=$D/watcher.log
last=$(date +%s); prevm=-1; miss=0; fake=($FAKE_STATES); fm=($FAKE_MTIME_SEQ); i=0
while true; do
  if [ -n "${FAKE_STATES:-}" ]; then st=${fake[$i]:-}; m=${fm[$i]:-0}; i=$((i+1)); sleep ${FAKE_SLEEP:-0}; else
    st=$(sacct -X -n -P -j $J -o State 2>/dev/null | head -1 | awk '{print $1}'); m=$(stat -c %Y $LOGF 2>/dev/null || echo 0); fi
  echo "$(date -Is) state=$st logmtime=$m" >> $WL
  if [ -z "$st" ]; then miss=$((miss+1)); [ $miss -ge 10 ] && { fin=DISAPPEARED; break; }; else miss=0; fi
  case "$st" in
    RUNNING) if [ "$m" != "$prevm" ]; then prevm=$m; last=$(date +%s); fi; [ $(( $(date +%s) - last )) -gt ${STALL_S:-1200} ] && { fin=STALLED; break; };;
    PENDING|COMPLETING|CONFIGURING|"") ;;
    TIMEOUT) fin=TIMEOUT; break;; COMPLETED) fin=COMPLETED; break;; *) fin=FAILED; break;;
  esac
  [ -n "${FAKE_STATES:-}" ] && [ $i -gt ${#fake[@]} ] && { fin=DISAPPEARED; break; }
  [ -n "${FAKE_STATES:-}" ] || sleep ${POLL_S:-60}
done
echo "$(date -Is) final=$fin" >> $WL
if [ -n "${FAKE_STATES:-}" ]; then echo "BRANCH $fin"; exit 0; fi
if [ $fin = COMPLETED ] && ! grep -q "$PAT" $LOGF 2>/dev/null; then fin=FAILED; fi
echo "$fin pattern=$PAT" > $D/watcher_verdict.txt
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $D --job $J --state $fin --delta $DELTA --wake none >> $WL 2>&1
