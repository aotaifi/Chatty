#!/bin/bash
# usage: pp_hop3_probe_watch.sh RUN JOB DELTA STALL_SEC POLL_SEC [FAKE_DIR]   one-job watcher of the two-hop rate probe; verdict on RUN/probe.log 'PROBE_DONE rc=N',
# Slurm state (FAILED/TIMEOUT/CANCELLED/OOM), disappearance (3 polls absent from squeue and sacct), stall (RUNNING, RUN/Q2_0/progress.txt older than STALL_SEC). Last step job_finish.sh --wake none.
RUN=$1; JOB=$2; DELTA=$3; STALL=$4; POLL=$5; FAKE=${6:-}
JF=${JF:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
fin() { echo "$(date '+%F %T') watcher final state $1 job $JOB ($2)" > $RUN/WATCHER_VERDICT.txt
  [ -n "$FAKE" ] && { echo "FAKE fin $1"; exit 0; }
  $JF --run $RUN --job $JOB --state $1 --delta $DELTA --wake none >> $RUN/WATCHER_VERDICT.txt 2>&1; exit 0; }
st() { if [ -n "$FAKE" ]; then cat $FAKE/state 2>/dev/null; return; fi; s=$(squeue -h -j $JOB -o %T 2>/dev/null); [ -n "$s" ] || s=$(sacct -j $JOB -X -n -P -o State 2>/dev/null | head -1); echo "$s"; }
miss=0
while true; do
  L=$(grep -h "PROBE_DONE" $RUN/probe.log 2>/dev/null | tail -1)
  case "$L" in *"rc=0"*) fin COMPLETED "$L";; *PROBE_DONE*) fin FAILED "$L";; esac
  s=$(st)
  case "$s" in *FAILED*|*OUT_OF_MEMORY*|*NODE_FAIL*|*CANCELLED*) sleep 5; grep -q PROBE_DONE $RUN/probe.log 2>/dev/null && continue; fin FAILED "slurm $s";; *TIMEOUT*) fin TIMEOUT "slurm $s";; esac
  if [ -z "$s" ]; then miss=$((miss+1)); [ $miss -ge 3 ] && fin DISAPPEARED "not in squeue/sacct"; else miss=0; fi
  case "$s" in *COMPLETED*) sleep 10; grep -q PROBE_DONE $RUN/probe.log 2>/dev/null || fin FAILED "slurm COMPLETED without PROBE_DONE";; esac
  if [ "$s" = RUNNING ] || [ "$(cat $FAKE/state 2>/dev/null)" = RUNNING ]; then
    t=$(stat -c %Y $RUN/Q2_0/progress.txt 2>/dev/null || stat -c %Y $RUN/run_metadata.txt 2>/dev/null || echo 0)
    [ "$t" -gt 0 ] && [ $(( $(date +%s) - t )) -gt $STALL ] && fin STALLED "progress.txt older than ${STALL}s"
  fi
  sleep $POLL
done
