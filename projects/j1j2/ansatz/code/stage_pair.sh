#!/bin/bash
# stage the 8x8 K-vs-F pair on Paderborn (code snapshot with mode F, inputs, X0, chains table, launcher), sha256-verified.  Submits nothing.  Needs VPN.  usage: stage_pair.sh
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; S1=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; P=/scratch/a/A.Otaifi/j1j2_runs/r8x8_pair; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_pair
SSHO="ssh -o BatchMode=yes -o HostName=login4"
# local snapshot: stage-1 two-swap snapshot code + the committed gfmc_b2.py / grade_hl.py (mode F)
mkdir -p $P/code/m1 $P/inputs; rsync -a $S1/ts/code/ $P/code/ --exclude='ej_check*' --exclude='s1_check*' --exclude='s1_known_case.py' --exclude='ts_known*'
cp $C/gfmc_b2.py $C/grade_hl.py $P/code/
rsync -a $S1/ts/inputs/params_final.npz $S1/ts/inputs/consts.json $S1/ts/inputs/theta_tail.npy $S1/ts/inputs/theta_last.npy $P/inputs/
for k in 0 1 2 3; do cp $S1/ts/inputs/X0_E1_$k.npy $P/inputs/; cp $S1/x0/X0_K_$k.npy $P/inputs/; done
(cd $P; sha256sum code/*.py code/m1/*.py inputs/* chains_pair.txt launch/grade_pair_pdb.sbatch) > $P/sha256_local.txt
$SSHO paderborn "mkdir -p $R/code/m1 $R/inputs $R/jaxcache $R/run/out"
rsync -a -e "$SSHO" $P/code/ paderborn:$R/code/; rsync -a -e "$SSHO" $P/inputs/ paderborn:$R/inputs/; rsync -a -e "$SSHO" $P/chains_pair.txt paderborn:$R/chains_pair.txt; rsync -a -e "$SSHO" $P/launch/grade_pair_pdb.sbatch paderborn:$R/grade_pair_pdb.sbatch
$SSHO paderborn "cd $R; sha256sum code/*.py code/m1/*.py inputs/* chains_pair.txt grade_pair_pdb.sbatch" > $P/sha256_remote.txt
diff <(sed 's#launch/grade_pair_pdb.sbatch#grade_pair_pdb.sbatch#' $P/sha256_local.txt | sort) <(sort $P/sha256_remote.txt) && echo "sha256 identical local/remote ($(wc -l < $P/sha256_remote.txt) files)"
