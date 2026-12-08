#!/bin/bash
# usage: s3p_r1_state_pair.sh DIR J1 J2 : one logical job submitted twice (two placements).  Prints the Slurm state of the job that took the lock (DIR/LOCK/job);
# PENDING while neither has started; scancels the still-pending twin once one is RUNNING/terminal (only these two ids, which this session submitted).  Writes DIR/chosen_job.
D=$1; J1=$2; J2=$3
st() { sacct -X -n -P -j $1 -o State 2>/dev/null | head -1 | cut -d' ' -f1; }
S1=$(st $J1); S2=$(st $J2); S1=${S1:-NOTFOUND}; S2=${S2:-NOTFOUND}
act() { case "$1" in RUNNING|COMPLETING|COMPLETED|FAILED|TIMEOUT*|OUT_OF_MEMORY|NODE_FAIL|CANCELLED*) return 0;; *) return 1;; esac; }
ch=""; [ -f $D/LOCK/job ] && ch=$(cat $D/LOCK/job)
if [ -z "$ch" ]; then
  if [ "$S1" = RUNNING ]; then ch=$J1; elif [ "$S2" = RUNNING ]; then ch=$J2; fi
fi
if [ -n "$ch" ]; then
  echo $ch > $D/chosen_job; [ "$ch" = "$J1" ] && { o=$J2; So=$S2; } || { o=$J1; So=$S1; }
  case "$So" in PENDING|CONFIGURING) scancel $o; echo "$(date -Is) cancelled twin $o (state $So), chosen $ch" >> $D/watcher_log.txt;; esac
  [ "$ch" = "$J1" ] && echo $S1 || echo $S2
else
  if act "$S1" && ! act "$S2"; then :; fi
  case "$S1,$S2" in PENDING,PENDING|PENDING,CONFIGURING|CONFIGURING,*|*,CONFIGURING) echo PENDING;; NOTFOUND,NOTFOUND) echo NOTFOUND;;
    PENDING,*|*,PENDING) echo PENDING;; *) echo "$S1" ;; esac
fi
