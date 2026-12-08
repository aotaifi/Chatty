#!/bin/bash
# (re-)arm the stage-A race watcher (pp8s_watch.sh) as a setsid orphan; safe to run twice; run after the 12-09 07:00 workstation reboot
# (Paderborn copies need the VPN: cd /project/theorie/a/A.Otaifi/paderborn && bash pc2-vpn-start, first).
R=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA
[ -f $R/watcher_pid.txt ] && kill -0 $(cat $R/watcher_pid.txt) 2>/dev/null && { echo "watcher already alive pid $(cat $R/watcher_pid.txt)"; exit 0; }
[ -f $R/watcher_verdict.txt ] && { echo "watcher already finished: $(cat $R/watcher_verdict.txt)"; exit 0; }
setsid nohup bash $R/code/pp8s_watch.sh $R >> $R/watcher.out 2>&1 < /dev/null &
echo $! > $R/watcher_pid.txt; sleep 2; echo "armed pid $(cat $R/watcher_pid.txt) ppid $(ps -o ppid= -p $(cat $R/watcher_pid.txt))"
