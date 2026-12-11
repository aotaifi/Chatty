#!/bin/bash
# pdb_array_state.sh JOB: aggregated Slurm state of a Paderborn array job (any PENDING/RUNNING -> RUNNING/PENDING; all COMPLETED -> COMPLETED; any TIMEOUT -> TIMEOUT; else FAILED; nothing known -> NOTFOUND; ssh error -> SSHFAIL)
J=$1
out=$(timeout 60 ssh -o BatchMode=yes -o HostName=login4 paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; sacct -X -n -P -j $J -o State" 2>/dev/null) || { echo SSHFAIL; exit 0; }
[ -z "$out" ] && { echo NOTFOUND; exit 0; }
s=$(echo "$out" | awk '{print $1}')
if echo "$s" | grep -q RUNNING; then echo RUNNING
elif echo "$s" | grep -qE 'PENDING|CONFIGURING|COMPLETING|REQUEUED'; then echo PENDING
elif ! echo "$s" | grep -vq COMPLETED; then echo COMPLETED
elif echo "$s" | grep -q TIMEOUT; then echo TIMEOUT
else echo FAILED; fi
