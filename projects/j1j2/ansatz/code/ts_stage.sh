#!/bin/bash
# stage the ts/ tree (code snapshot, inputs, X0, chain tables, launchers, probe) on Paderborn, sha256-verified.  Submits nothing.  Needs VPN.
set -euo pipefail
RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1/ts; SSHO="ssh -o BatchMode=yes -o HostName=login4"
$SSHO paderborn "mkdir -p $R/code/m1 $R/inputs $R/jaxcache $R/run $R/probe"
rsync -a -e "$SSHO" $RUNS/ts/code/ paderborn:$R/code/ --exclude='ej_check*' --exclude='s1_check*' --exclude='s1_known_case.py'
rsync -a -e "$SSHO" $RUNS/ts/inputs/ paderborn:$R/inputs/
for a in E1 S1 EJ4 EJ13 B1 Eb13 Eb4; do rsync -a -e "$SSHO" $RUNS/$a/chains_$a.txt paderborn:$R/chains_$a.txt; rsync -a -e "$SSHO" $RUNS/$a/launch/grade_ts_pdb.sbatch paderborn:$R/grade_ts_pdb.sbatch; done
rsync -a -e "$SSHO" $RUNS/ts/probe/ paderborn:$R/probe/
(cd $RUNS/ts; sha256sum code/*.py code/m1/*.py inputs/params_final.npz inputs/consts.json inputs/theta_*.npy | grep -v -E 'ej_check|s1_check|s1_known') > /tmp/ts_local_sha.$$
$SSHO paderborn "cd $R; sha256sum code/*.py code/m1/*.py inputs/params_final.npz inputs/consts.json inputs/theta_*.npy" > /tmp/ts_remote_sha.$$
diff <(sort /tmp/ts_local_sha.$$) <(sort /tmp/ts_remote_sha.$$) && echo "sha256 identical local/remote ($(wc -l < /tmp/ts_remote_sha.$$) files)"; rm -f /tmp/ts_local_sha.$$ /tmp/ts_remote_sha.$$
