#!/bin/bash
# ws8r5_launch.sh: ROUND 5 PRE-SCORE 8x8 launcher.  Waits (bounded) until partition th-ws accepts jobs (it was in DRAIN for the 2026-12-17 patchday), then submits the master and the worker array through tools/submit.sh and arms
# the durable watchers (ws8_watch.sh -> tools/job_finish.sh --wake none).  Writes R/launch_ids.txt ("master=<id> workers=<id>") only from the ids sbatch printed.  Start with: setsid nohup ws8r5_launch.sh > R/launch.log 2>&1 &
# Test hooks: CHECK_CMD (replaces the sinfo check), DEADLINE_S (wait bound, default 14 h), POLL (s).
R=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r5pre; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; T=/project/theorie/a/A.Otaifi/tools
POOL=/scratch/a/A.Otaifi/wsloop_8x8_data/pool5; NW=${NW:-57}; NCORES=$(( NW * 6 + 6 )); CHECK_CMD=${CHECK_CMD:-"sinfo -h -p th-ws -o %a"}; DEADLINE_S=${DEADLINE_S:-50400}; POLL=${POLL:-120}; T0=$(date +%s)
say() { echo "$(date -Is) $*"; }
while true; do
  st=$($CHECK_CMD 2>/dev/null | sort -u | tr '\n' ' ')
  [ "$st" = "up " ] && break
  [ $(( $(date +%s) - T0 )) -gt $DEADLINE_S ] && { say "th-ws still not up after ${DEADLINE_S}s (state: $st); nothing submitted"; exit 1; }
  sleep $POLL
done
say "th-ws up; submitting"
rm -f $POOL/STOP
out=$($T/submit.sh $R/main $C/ws8r5.sbatch -p th-ws -c 6 --mem=22G --time=04:00:00 --export=ALL,POOL=$POOL,NCORES_TOTAL=$NCORES,CAP_CORE_H=${CAP:-200},X43=0,RUNDIR=$R/main,WS_STALE=7200 --job-name=ws8r5 --output=$R/main/slurm/%x-%j.out 2>&1); echo "$out" | tail -3
MID=$(echo "$out" | sed -n 's/^submitted \([0-9][0-9]*\)$/\1/p' | tail -1)
[ -n "$MID" ] || { say "master submission failed; nothing else submitted"; exit 2; }
out=$($T/submit.sh $R/workers $C/ws8r5worker.sbatch -p th-ws -c 6 --mem=8G --time=04:00:00 --array=0-$((NW - 1)) --dependency=after:$MID --export=ALL,POOL=$POOL,IDLE_MIN=8 --job-name=ws8r5w --output=$R/workers/slurm/%x-%A_%a.out 2>&1); echo "$out" | tail -3
WID=$(echo "$out" | sed -n 's/^submitted \([0-9][0-9]*\)$/\1/p' | tail -1)
[ -n "$WID" ] || { say "worker submission failed; cancelling master $MID"; scancel $MID; exit 3; }
echo "master=$MID workers=$WID" > $R/launch_ids.txt; say "master=$MID workers=$WID"
setsid nohup $C/ws8_watch.sh $R/main $MID stdout_main.txt 3600 > /dev/null 2>&1 < /dev/null &
setsid nohup $C/ws8_watch.sh $R/workers $WID 'slurm/*.out' 999999999 > /dev/null 2>&1 < /dev/null &
sleep 5; ps -o pid,ppid,cmd -C ws8_watch.sh | head -5 >> $R/launch.log
exit 0
