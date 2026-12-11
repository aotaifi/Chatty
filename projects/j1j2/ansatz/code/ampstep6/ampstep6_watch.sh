#!/bin/bash
# ampstep6_watch.sh RUN JOB STDOUT_GLOB STALL_S : durable watcher of one ampstep_6x6 job (copied from ppsum6/copy6_watch.sh) (array or single); start with setsid nohup.
# Per poll (POLL s): sacct states of all tasks. All COMPLETED -> COMPLETED; any FAILED/NODE_FAIL/CANCELLED/OUT_OF_MEMORY/... -> FAILED
# (rest cancelled); TIMEOUT -> TIMEOUT; RUNNING with no new PROGRESS line in RUN/STDOUT_GLOB for STALL_S s -> scancel, STALLED;
# sacct empty for 10 polls -> DISAPPEARED; PENDING forever is bounded by MAXWAIT_S (default 4 d) -> STALLED.
# Then tools/job_finish.sh --wake none. Test hooks: FAKE_SACCT (cmd JOB -> states), NOCANCEL=1, NOFINISH=1, POLL, STALL_S.
R=$1; J=$2; G=$3; STALL_S=${4:-7200}; POLL=${POLL:-120}; MAXWAIT_S=${MAXWAIT_S:-345600}
DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher_$J.log
states() { if [ -n "${FAKE_SACCT:-}" ]; then $FAKE_SACCT $J; else sacct -X -n -P -j $J -o State 2>/dev/null | sed 's/ .*//'; fi; }
nprog() { cat $R/$G 2>/dev/null | grep -c PROGRESS; }
say() { echo "$(date -Is) $*" >> $LOG; }
T0=$(date +%s); last=$T0; prev=-1; miss=0; fin=""
while [ -z "$fin" ]; do
  st=$(states); n=$(nprog); say "job $J [$(echo $st | tr '\n' ' ')] progress=$n"
  tot=0; live=0; run=0; done_=0; bad=""
  for s in $st; do tot=$((tot+1)); case "$s" in
    COMPLETED) done_=$((done_+1));; RUNNING) live=$((live+1)); run=1;;
    PENDING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING) live=$((live+1));; *) bad=$s;; esac; done
  if [ $tot -eq 0 ]; then miss=$((miss+1)); [ $miss -ge 10 ] && fin=DISAPPEARED
  else miss=0
    if [ -n "$bad" ]; then [ $live -gt 0 ] && { [ -n "${NOCANCEL:-}" ] || scancel $J; say "scancel $J"; }; [ "$bad" = TIMEOUT ] && fin=TIMEOUT || fin=FAILED
    elif [ $live -eq 0 ]; then fin=COMPLETED
    else
      [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }
      [ $run -eq 0 ] && last=$(date +%s)
      if [ $(( $(date +%s) - last )) -gt $STALL_S ]; then [ -n "${NOCANCEL:-}" ] || scancel $J; say "scancel $J (stall)"; fin=STALLED; fi
      [ $(( $(date +%s) - T0 )) -gt $MAXWAIT_S ] && fin=STALLED
    fi
  fi
  [ -z "$fin" ] && sleep $POLL
done
echo "$fin job=$J" > $R/watcher_verdict_$J.txt; say "final $fin"
[ -n "${NOFINISH:-}" ] && { echo "BRANCH $fin"; exit 0; }
/project/theorie/a/A.Otaifi/tools/job_finish.sh --run $R --job $J --state $fin --delta $DELTA --wake none >> $LOG 2>&1
