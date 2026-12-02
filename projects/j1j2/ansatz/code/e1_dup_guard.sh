#!/bin/bash
# E1 duplicate guard (lead rule c): when one placement has all 4 E1 chains RUNNING, scancel the other's E1 jobs and stop its watcher.
# env overrides for tests: PDB_RUNNING_CMD (prints count), A40_RUNNING_CMD (prints count), CANCEL_A40_CMD, CANCEL_PDB_CMD, MAXLOOPS
A=${A40_JOBS:-18375460,18375461,18375462,18375463}; P=4535693; LOG=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/E1_a40/dup_guard.log
PDB_RUNNING_CMD=${PDB_RUNNING_CMD:-"ssh -o BatchMode=yes -o ConnectTimeout=25 -o HostName=login4 paderborn 'export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; sacct -X -n -P -j $P -o State' | grep -c '^RUNNING'"}
A40_RUNNING_CMD=${A40_RUNNING_CMD:-"sacct -X -n -P -j $A -o State | grep -c '^RUNNING'"}
CANCEL_A40_CMD=${CANCEL_A40_CMD:-"scancel ${A//,/ }; kill \$(cat /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/E1_a40/watcher_pid.txt)"}
CANCEL_PDB_CMD=${CANCEL_PDB_CMD:-"ssh -o BatchMode=yes -o ConnectTimeout=25 -o HostName=login4 paderborn 'export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; scancel $P'; kill \$(cat /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/E1/watcher_pid.txt)"}
for ((i=0;i<${MAXLOOPS:-1500};i++)); do   # 1500 x 120 s = 50 h
  pr=$(eval "$PDB_RUNNING_CMD" 2>/dev/null | tail -1); ar=$(eval "$A40_RUNNING_CMD" 2>/dev/null | tail -1)
  if [ "${pr:-0}" -ge 4 ]; then echo "$(date -Is) PDB has 4 running -> cancel A40: $(eval "$CANCEL_A40_CMD" 2>&1)" >> $LOG; echo "$(date -Is) DONE cancelled=A40" >> $LOG; exit 0; fi
  if [ "${ar:-0}" -ge 4 ]; then echo "$(date -Is) A40 has 4 running -> cancel PDB: $(eval "$CANCEL_PDB_CMD" 2>&1)" >> $LOG; echo "$(date -Is) DONE cancelled=PDB" >> $LOG; exit 0; fi
  sleep ${GUARD_POLL:-120}
done
echo "$(date -Is) guard timed out" >> $LOG
