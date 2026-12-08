#!/bin/bash
# re-arm the pp8 race/follow watcher (after the 12-09 07:00 workstation reboot; safe to run twice). Job ids from JOB_IDS.txt (gpu first, cpu second).
R=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure
[ -f $R/watcher_pid.txt ] && kill -0 $(cat $R/watcher_pid.txt) 2>/dev/null && { echo "watcher already alive pid $(cat $R/watcher_pid.txt)"; exit 0; }
G=$(grep -m1 'DEV=gpu' $R/JOB_IDS.txt | awk '{print $3}'); P=$(grep -m1 'DEV=cpu' $R/JOB_IDS.txt | awk '{print $3}')
[[ "$G" =~ ^[0-9]+$ && "$P" =~ ^[0-9]+$ ]] || { echo "job ids missing"; exit 1; }
setsid nohup bash $R/code/pp8_watch.sh $R $G $P > $R/watcher.out 2>&1 < /dev/null &
echo $! > $R/watcher_pid.txt; sleep 1; echo "armed pid $(cat $R/watcher_pid.txt) ppid $(ps -o ppid= -p $(cat $R/watcher_pid.txt)) gpu $G cpu $P"
