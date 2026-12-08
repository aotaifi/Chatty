#!/bin/bash
# ppsum46_watch.sh RUN STEP : durable watcher of one step (prep, fixed, grow, control) of the 4x6 ppsum test, across its 2-day pieces.
# Start with setsid nohup (re-parented to PID 1); rearm_watchers.sh restarts it after a workstation reboot.
# Follows the last job id in RUN/<step>_jobs.txt (the launcher appends the next piece when its time guard hits, the prep job appends
# the first fixed/control pieces). Per poll: sacct state of every array task.
#  - all tasks COMPLETED: 'STEP <step> DONE' in RUN/<step>_t0.stdout -> final COMPLETED; a newer id in the jobs file -> follow it;
#    otherwise a failure.
#  - a task ended in any other state (FAILED, NODE_FAIL, CANCELLED, TIMEOUT, OUT_OF_MEMORY, PREEMPTED, BOOT_FAIL) -> the rest of the
#    array is cancelled; failure.
#  - RUNNING with no new PROGRESS line in RUN/<step>_t*.stdout for STALL_S s -> cancel, failure (STALLED).
#  - sacct empty for 10 polls -> failure (DISAPPEARED).
#  Failure: resubmitted ONCE per step (RUN/<step>_resubmits.txt) with the same args (tools/submit.sh, resumes from the files);
#  a second failure is final with its state. No jobs file yet: waits; final FAILED if the prep watcher's final state is not COMPLETED.
# Then tools/job_finish.sh --wake none. Test hooks: FAKE_SACCT (cmd JOB -> one state per line), FAKE_SUBMIT (cmd STEP -> new id),
# NOCANCEL=1, POLL, STALL_S, NOFINISH=1.
R=$1; S=$2; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}
LOG=$R/watcher_$S.log; POLL=${POLL:-120}; STALL_S=${STALL_S:-7200}; JF=$R/${S}_jobs.txt; RS=$R/${S}_resubmits.txt
states() { if [ -n "${FAKE_SACCT:-}" ]; then $FAKE_SACCT $1; else sacct -X -n -P -j $1 -o State 2>/dev/null | sed 's/ .*//'; fi; }
nprog() { cat $R/${S}_t*.stdout 2>/dev/null | grep -c PROGRESS; }
say() { echo "$(date -Is) $*" >> $LOG; }
cancel() { [ -n "${NOCANCEL:-}" ] || scancel $1; say "scancel $1"; }
resubmit() {
  local n; n=$(cat $RS 2>/dev/null || echo 0)
  [ "$n" -ge 1 ] && return 1
  echo $((n + 1)) > $RS
  local id
  if [ -n "${FAKE_SUBMIT:-}" ]; then id=$($FAKE_SUBMIT $S)
  else id=$(/project/theorie/a/A.Otaifi/tools/submit.sh $R $R/code/ppsum46.sbatch $(cat $R/${S}_submit_args.txt) 2>>$LOG | grep -oE 'submitted [0-9]+' | awk '{print $2}'); fi
  [[ "$id" =~ ^[0-9]+$ ]] || { say "resubmit FAILED"; return 1; }
  echo $id >> $JF; say "resubmitted $S as $id after $1"; return 0
}
miss=0; prev=-1; last=$(date +%s); fin=""; J=""
while [ -z "$fin" ]; do
  if [ ! -s $JF ]; then
    pv=$(cat $R/watcher_verdict_prep.txt 2>/dev/null | awk '{print $1}')
    if [ -n "$pv" ] && [ "$pv" != COMPLETED ]; then fin=FAILED; J=none; say "never submitted; prep final $pv"; break; fi
    say "waiting for the first $S job"; sleep $POLL; continue
  fi
  Jn=$(tail -1 $JF); [ "$Jn" != "$J" ] && { J=$Jn; miss=0; prev=-1; last=$(date +%s); say "following $S job $J"; }
  st=$(states $J | sort | uniq -c | awk '{printf "%s:%s ", $2, $1}'); n=$(nprog); say "job $J [$st] progress=$n"
  bad=""; live=0; done_=0; tot=0
  for s in $(states $J); do
    tot=$((tot + 1))
    case "$s" in
      COMPLETED) done_=$((done_ + 1));;
      RUNNING|PENDING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING) live=$((live + 1));;
      *) bad=$s;;
    esac
  done
  fail=""
  if [ $tot -eq 0 ]; then miss=$((miss + 1)); [ $miss -ge 10 ] && fail=DISAPPEARED
  else miss=0
    if [ -n "$bad" ]; then [ $live -gt 0 ] && cancel $J; case "$bad" in TIMEOUT) fail=TIMEOUT;; *) fail=FAILED;; esac
    elif [ $live -gt 0 ]; then
      if states $J | grep -q RUNNING; then
        [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }
        [ $(( $(date +%s) - last )) -gt $STALL_S ] && { cancel $J; fail=STALLED; }
      else last=$(date +%s); fi
    else   # all completed
      if grep -q "^STEP $S DONE" $R/${S}_t0.stdout 2>/dev/null; then fin=COMPLETED
      elif [ "$(tail -1 $JF)" != "$J" ]; then say "piece $J chained to $(tail -1 $JF)"
      else fail=FAILED; fi
    fi
  fi
  if [ -n "$fail" ]; then
    say "piece $J ended: $fail"
    resubmit $fail || fin=$fail
  fi
  [ -z "$fin" ] && sleep $POLL
done
echo "$fin job=$J step=$S" > $R/watcher_verdict_$S.txt; say "final $fin"
[ -n "${NOFINISH:-}" ] && { echo "BRANCH $fin"; exit 0; }
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $J --state $fin --delta $DELTA --wake none >> $LOG 2>&1
