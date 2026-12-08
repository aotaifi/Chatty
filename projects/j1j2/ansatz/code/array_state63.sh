#!/bin/bash
# one Slurm state for a local array job $1 of N=${2:-63} tasks: PENDING if any pending, RUNNING if any running, TIMEOUT if any timeout, COMPLETED only if N COMPLETED, else the first bad state; NOTFOUND if unknown.
J=$1; N=${2:-63}; S=$(sacct -X -j $J -n -P -o JobID,State 2>/dev/null | grep -E "^${J}_" | cut -d'|' -f2 | cut -d' ' -f1)
[ -z "$S" ] && { echo NOTFOUND; exit; }
echo "$S" | grep -q -E "PENDING|REQUEUED|CONFIGURING" && { echo PENDING; exit; }
echo "$S" | grep -q -E "RUNNING|COMPLETING" && { echo RUNNING; exit; }
echo "$S" | grep -q TIMEOUT && { echo TIMEOUT; exit; }
[ $(echo "$S" | grep -c COMPLETED) -eq $N ] && echo COMPLETED || echo "$S" | grep -v COMPLETED | head -1
