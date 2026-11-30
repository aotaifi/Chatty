#!/bin/bash
# durable watcher for a40_audit jobs. usage: a40_audit_watch.sh JOBID RUNDIR   env STALL (1800 s), POLL (120 s), test hooks A40_SACCT A40_FIN A40_DELTA
JOB=$1; RUN=$2; STALL=${STALL:-1800}; POLL=${POLL:-120}
FIN=${A40_FIN:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}; DELTA=${A40_DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; SACCT=${A40_SACCT:-sacct}
miss=0
while true; do
  st=$($SACCT -j "$JOB" -X -n -P -o State 2>/dev/null | head -n 1 | sed 's/ .*//'); now=$(date +%s)
  if [ -z "$st" ]; then miss=$((miss+1)); [ $miss -ge 5 ] && { state=DISAPPEARED; break; }
  else miss=0
    case "$st" in
      COMPLETED) if grep -q A40_AUDIT_DONE "$RUN/run_metadata.txt" 2>/dev/null; then state=COMPLETED; else state=FAILED; fi; break;;
      FAILED|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL) state=FAILED; break;;
      TIMEOUT) state=TIMEOUT; break;;
      RUNNING) ref=$(stat -c %Y "$RUN/audit.log" "$RUN/gpu_util.csv" 2>/dev/null | sort -n | tail -1); [ -n "$ref" ] && [ $((now-ref)) -gt "$STALL" ] && { state=STALLED; break; };;
    esac
  fi
  sleep "$POLL"
done
echo "$state $(date -Is)" > "$RUN/watcher_verdict.txt"
exec "$FIN" --run "$RUN" --job "$JOB" --state "$state" --delta "$DELTA" --wake none
