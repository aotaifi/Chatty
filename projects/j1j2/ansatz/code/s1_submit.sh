#!/bin/bash
# usage: s1_submit.sh RUNDIR LAUNCHER LOGFILE DONE_PATTERN STALL_S [sbatch args e.g. --dependency=afterok:ID]
# submits through tools/submit.sh (preflight), arms a durable setsid watcher (s1_watch.sh, --wake none) in the same action, prints the job id and the watcher pid + ppid.
# The submitting owner then starts:  R='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} VERDICT job <ID>:'; until grep -qE "$R" <delta_today.md>; do sleep 120; done; grep -E "$R" <delta_today.md>
RUN=$1; LAU=$2; LOGF=$3; PAT=$4; ST=$5; shift 5
C=$(cd "$(dirname "$0")" && pwd)
out=$(bash /project/theorie/a/A.Otaifi/tools/submit.sh "$RUN" "$LAU" "$@") || { echo "$out"; exit 1; }
echo "$out" | tail -3
jid=$(echo "$out" | sed -n 's/^submitted //p' | tail -1); [ -n "$jid" ] || { echo "no job id captured"; exit 2; }
STALL_S=$ST setsid nohup $C/s1_watch.sh $jid $RUN $LOGF "$PAT" > /dev/null 2>&1 < /dev/null &
w=$!; echo "job $jid watcher pid $w ppid $(ps -o ppid= -p $w)"
