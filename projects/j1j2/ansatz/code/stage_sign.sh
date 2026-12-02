#!/bin/bash
# stage the 8x8 sign test (SN vs P0) on Paderborn: code snapshot (mode SN), inputs, X0, chains table, launcher, sha256-verified.  Submits nothing.  Needs VPN.  usage: stage_sign.sh
# The local run dir /scratch/a/A.Otaifi/j1j2_runs/r8x8_sign already holds code/ (stage-1 two-swap snapshot + gfmc_b2.py/grade_hl.py/run_stop.py/stop_rule.py of the commit named in code/COMMIT.txt), inputs/, chains_sign.txt, launch/.
set -euo pipefail
P=/scratch/a/A.Otaifi/j1j2_runs/r8x8_sign; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_sign; SSHO="ssh -o BatchMode=yes -o HostName=login4"
(cd $P; sha256sum code/*.py code/m1/*.py inputs/* chains_sign.txt launch/grade_sign_pdb.sbatch) > $P/sha256_local.txt
$SSHO paderborn "mkdir -p $R/code/m1 $R/inputs $R/jaxcache $R/run/out"
rsync -a -e "$SSHO" $P/code/ paderborn:$R/code/; rsync -a -e "$SSHO" $P/inputs/ paderborn:$R/inputs/; rsync -a -e "$SSHO" $P/chains_sign.txt paderborn:$R/chains_sign.txt; rsync -a -e "$SSHO" $P/launch/grade_sign_pdb.sbatch paderborn:$R/grade_sign_pdb.sbatch
$SSHO paderborn "cd $R; sha256sum code/*.py code/m1/*.py inputs/* chains_sign.txt grade_sign_pdb.sbatch" > $P/sha256_remote.txt
diff <(sed 's#launch/grade_sign_pdb.sbatch#grade_sign_pdb.sbatch#' $P/sha256_local.txt | sort) <(sort $P/sha256_remote.txt) && echo "sha256 identical local/remote ($(wc -l < $P/sha256_remote.txt) files)"
