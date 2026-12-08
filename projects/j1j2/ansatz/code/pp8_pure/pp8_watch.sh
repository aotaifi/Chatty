#!/bin/bash
# pp8_watch.sh RUN GPUJOB CPUJOB : race + follow watcher for the pure-PP 8x8 training (two copies of one run, theorie Slurm both).
# Race: the first copy with a PROGRESS line in its train.log wins; the other is scancelled (own job) and verified. Then follow the winner:
# COMPLETED/FAILED/TIMEOUT/DISAPPEARED from sacct (10 empty polls), STALLED if no new PROGRESS line for STALL_S (6000 s = 2x the checkpoint
# interval at <= 30 s/step). Verdict: COMPLETED needs 'STOP_REASON' in the winner's train.log. Writes RUN/WINNER.txt, RUN/watcher_verdict.txt,
# then tools/job_finish.sh --wake none. Test hooks: FAKE_SACCT (cmd: JOB -> state), POLL, STALL_S, NOFINISH=1 (skip job_finish), NOCANCEL=1.
R=$1; G=$2; P=$3; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher.log; POLL=${POLL:-120}; STALL_S=${STALL_S:-6000}
st() { if [ -n "${FAKE_SACCT:-}" ]; then $FAKE_SACCT $1; else sacct -X -n -P -j $1 -o State 2>/dev/null | head -1 | sed 's/ .*//'; fi; }
np_() { grep -c PROGRESS $R/train_$1/train.log 2>/dev/null || echo 0; }
ended() { case "$1" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED) return 0;; *) return 1;; esac; }
say() { echo "$(date -Is) $*" >> $LOG; }
W=""; WJ=""
while [ -z "$W" ]; do
  sg=$(st $G); sp=$(st $P); ng=$(np_ gpu); nc=$(np_ cpu); say "race gpu $G $sg n=$ng | cpu $P $sp n=$nc"
  if [ "$ng" -gt 0 ]; then W=gpu; WJ=$G; L=$P; elif [ "$nc" -gt 0 ]; then W=cpu; WJ=$P; L=$G;
  elif ended "$sg" && ended "$sp"; then W=none; WJ=$G; break; fi
  [ -z "$W" ] && sleep $POLL
done
if [ "$W" = none ]; then fin=FAILED; say "both ended before any PROGRESS: gpu $sg cpu $sp"; echo "none" > $R/WINNER.txt
else
  echo "$R/train_$W job $WJ" > $R/WINNER.txt; say "winner $W ($WJ); cancelling $L"
  if [ -z "${NOCANCEL:-}" ]; then scancel $L; sleep 10; say "loser $L state $(st $L)"; fi
  miss=0; prev=-1; last=$(date +%s)
  while true; do
    s=$(st $WJ); n=$(np_ $W); say "follow $WJ $s n=$n"
    if [ -z "$s" ]; then miss=$((miss+1)); [ $miss -ge 10 ] && { fin=DISAPPEARED; break; }; else miss=0; fi
    if ended "$s"; then case "$s" in COMPLETED) fin=COMPLETED;; TIMEOUT) fin=TIMEOUT;; *) fin=FAILED;; esac; break; fi
    if [ "$s" = RUNNING ]; then [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }; [ $(( $(date +%s) - last )) -gt $STALL_S ] && { fin=STALLED; break; }; fi
    sleep $POLL
  done
  [ $fin = COMPLETED ] && ! grep -q STOP_REASON $R/train_$W/train.log 2>/dev/null && fin=FAILED
fi
echo "$fin winner=$W job=$WJ" > $R/watcher_verdict.txt; say "final $fin"
[ -n "${NOFINISH:-}" ] && { echo "BRANCH $fin"; exit 0; }
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $WJ --state $fin --delta $DELTA --wake none >> $LOG 2>&1
