#!/bin/bash
# prints the Slurm state of Paderborn job $1 (SSHFAIL if ssh/VPN is down, NOTFOUND if sacct knows nothing)
out=$(ssh -o BatchMode=yes -o ConnectTimeout=25 -o HostName=login4 paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; sacct -X -n -P -j $1 -o State | head -1" 2>/dev/null) || { echo SSHFAIL; exit 0; }
out=$(echo "$out" | cut -d' ' -f1); echo "${out:-NOTFOUND}"
