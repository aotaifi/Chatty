#!/bin/bash
# Durable watcher (cluster-jobs skill).  usage: watch_job.sh RUN JOB STALL_SEC POLL_SEC DELTA
# env (all optional, defaults = local Slurm on the theorie cluster):
#   STATE_CMD  prints the Slurm state of the job (PENDING RUNNING COMPLETED FAILED TIMEOUT CANCELLED ...), "NOTFOUND" if the queue/accounting does not know it, "SSHFAIL" if it could not ask
#   SYNC_CMD   run every poll before the heartbeat check (e.g. rsync of the remote run dir)
#   HB_CMD     prints the epoch seconds of the newest heartbeat (progress line / log mtime) or nothing
#   DONE_FILE, DONE_KEY: the run's OWN verdict line (grep -q KEY FILE after the final sync); COMPLETED needs it, else the state is FAILED
#   POST_CMD   run once after the final sync (gate / analysis helper)
#   FIN        job_finish.sh (tests substitute a recorder)
# Verdict branches: COMPLETED, FAILED (terminal state not COMPLETED, or COMPLETED without the verdict line), TIMEOUT, STALLED (RUNNING, heartbeat older than STALL_SEC), DISAPPEARED (NOTFOUND 5 polls in a row).
# Writes RUN/watcher_verdict.txt, then calls FIN --run RUN --job JOB --state S --delta DELTA --wake none.
RUN=$1; JOB=$2; STALL=$3; POLL=$4; DELTA=$5; FIN=${FIN:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
STATE_CMD=${STATE_CMD:-"sacct -X -n -P -j $JOB -o State | head -1 | cut -d' ' -f1"}
HB_CMD=${HB_CMD:-"find $RUN -type f \\( -name 'progress.txt' -o -name '*.log' -o -name '*.out' \\) -printf '%T@\\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1"}
echo $$ > $RUN/watcher_pid.txt; echo "$(date -Is) watcher armed pid $$ job $JOB stall $STALL poll $POLL" >> $RUN/watcher_log.txt
nf=0; S=""; st=""
while true; do
  sleep $POLL
  [ -n "${SYNC_CMD:-}" ] && eval "$SYNC_CMD" >> $RUN/watcher_log.txt 2>&1
  st=$(eval "$STATE_CMD" 2>/dev/null | head -1); st=${st:-NOTFOUND}
  echo "$(date -Is) state $st" >> $RUN/watcher_log.txt
  case "$st" in
    SSHFAIL) continue;;
    PENDING|CONFIGURING|COMPLETING|REQUEUED) nf=0; continue;;
    RUNNING)
      nf=0; hb=$(eval "$HB_CMD" 2>/dev/null | head -1); age=$(( $(date +%s) - ${hb:-$(date +%s)} ))
      if [ $age -gt $STALL ]; then S=STALLED; break; fi;;
    NOTFOUND) nf=$((nf+1)); if [ $nf -ge 5 ]; then S=DISAPPEARED; break; fi;;
    COMPLETED) S=COMPLETED; break;;
    TIMEOUT*) S=TIMEOUT; break;;
    *) S=FAILED; break;;
  esac
done
[ -n "${SYNC_CMD:-}" ] && eval "$SYNC_CMD" >> $RUN/watcher_log.txt 2>&1
if [ "$S" = COMPLETED ]; then
  if [ -n "${DONE_FILE:-}" ] && ! grep -q "$DONE_KEY" "$DONE_FILE" 2>/dev/null; then S=FAILED; echo "completed by Slurm but no verdict line '$DONE_KEY' in $DONE_FILE" >> $RUN/watcher_log.txt; fi
fi
[ -n "${POST_CMD:-}" ] && eval "$POST_CMD" > $RUN/post.log 2>&1
echo "$(date -Is) $S job $JOB state_last=$st" > $RUN/watcher_verdict.txt
$FIN --run $RUN --job $JOB --state $S --delta $DELTA --wake none
