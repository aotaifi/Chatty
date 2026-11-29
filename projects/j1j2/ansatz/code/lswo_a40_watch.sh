#!/bin/bash
# Durable watcher for the local A40 L-SWO job.  usage: lswo_a40_watch.sh JOBID RUNDIR   (env STALL s, POLL s; test hooks R1_SACCT, R1_NOW, R1_FIN, R1_DELTA)
# Fires on COMPLETED (cx_r1.json "done": true, no "stop"), FAILED/CANCELLED/NODE_FAIL/OOM, TIMEOUT, DISAPPEARED (5 polls with no sacct row), STALLED
# (RUNNING and newest of round_1/progress.txt, progress.txt, run_metadata.txt older than STALL s; 5400 covers the ~40 min table pass without progress lines).
# Last step: job_finish.sh --wake none (VERDICT line in delta_today.md).
JOB=$1; RUN=$2; STALL=${STALL:-5400}; POLL=${POLL:-120}
FIN=${R1_FIN:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
DELTA=${R1_DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}
SACCT=${R1_SACCT:-sacct}
miss=0
while true; do
  st=$($SACCT -j "$JOB" -X -n -P -o State 2>/dev/null | head -1 | sed 's/ .*//')
  now=$(date +%s)
  if [ -z "$st" ]; then miss=$((miss+1)); [ $miss -ge 5 ] && { state=DISAPPEARED; break; }
  else miss=0
    case "$st" in
      COMPLETED) if grep -q '"done": true' "$RUN/cx_r1.json" 2>/dev/null && ! grep -q '"stop"' "$RUN/cx_r1.json"; then state=COMPLETED; else state=FAILED; fi; break;;
      FAILED|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL) state=FAILED; break;;
      TIMEOUT) state=TIMEOUT; break;;
      RUNNING) ref=$(stat -c %Y "$RUN/round_1/progress.txt" "$RUN/progress.txt" "$RUN/run_metadata.txt" 2>/dev/null | sort -n | tail -1)
               [ -n "$ref" ] && [ $((now-ref)) -gt "$STALL" ] && { state=STALLED; break; };;
    esac
  fi
  sleep "$POLL"
done
echo "$state $(date -Is)" > "$RUN/watcher_verdict.txt"
exec "$FIN" --run "$RUN" --job "$JOB" --state "$state" --delta "$DELTA" --wake none
