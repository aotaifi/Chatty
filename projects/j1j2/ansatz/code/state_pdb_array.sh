#!/bin/bash
# aggregate Slurm state of Paderborn array job $1: PENDING if any task pending, RUNNING if any running, COMPLETED if all completed, TIMEOUT if any timeout, else FAILED; SSHFAIL / NOTFOUND as state_pdb.sh
out=$(ssh -o BatchMode=yes -o ConnectTimeout=25 -o HostName=login4 paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; sacct -X -n -P -j $1 -o State" 2>/dev/null) || { echo SSHFAIL; exit 0; }
s=$(echo "$out" | cut -d' ' -f1 | sed '/^$/d'); [ -z "$s" ] && { echo NOTFOUND; exit 0; }
echo "$s" | grep -qE '^(PENDING|CONFIGURING)' && { echo PENDING; exit 0; }; echo "$s" | grep -qE '^(RUNNING|COMPLETING)' && { echo RUNNING; exit 0; }
echo "$s" | grep -q '^TIMEOUT' && { echo TIMEOUT; exit 0; }; [ "$(echo "$s" | grep -vc '^COMPLETED')" = 0 ] && echo COMPLETED || echo FAILED
