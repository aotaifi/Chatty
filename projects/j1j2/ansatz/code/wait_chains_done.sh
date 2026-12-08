#!/bin/bash
# wait_chains_done.sh N DIR... : block until >= N distinct chain names X1_<j> have a finished s3_grade.log
# ("COST stage grade" line) in any of the DIRs; prints the finished chains. Re-armable after a reboot.
N=$1; shift
while true; do
  done_list=$(for d in "$@"; do grep -l "COST stage grade" $d/X1_*/s3_grade.log 2>/dev/null; done | sed -E 's#.*/(X1_[0-9]+)/s3_grade.log#\1#' | sort -u)
  c=$(echo "$done_list" | grep -c X1_)
  [ "$c" -ge "$N" ] && { echo "CHAINS_DONE $c: $(echo $done_list) $(date -Is)"; for d in "$@"; do grep -l "COST stage grade" $d/X1_*/s3_grade.log 2>/dev/null; done; exit 0; }
  sleep 300
done
