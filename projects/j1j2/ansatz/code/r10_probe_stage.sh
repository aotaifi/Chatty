#!/bin/bash
# Stage the 10x10 code probe on Paderborn (code snapshot + inputs) and write the local run dir's inputs.  usage: r10_probe_stage.sh   (no submission)
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; M1=$C/../../experiments/addon_10x10/m1_code
L=/scratch/a/A.Otaifi/j1j2_runs/r10_codeprobe; R=/scratch/hpc-prf-ppdmrg/hpcalot/r10_codeprobe; E="ssh -o BatchMode=yes -o HostName=login4"
mkdir -p $L/inputs $L/launch
cp /scratch/a/A.Otaifi/rbmppL/prod/rbL10_prod/params_04150.npz $L/inputs/params_04150.npz
cp /scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz $L/inputs/params_rb8.npz
cp /scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/consts.json $L/inputs/consts_rb8.json
cp /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/ts/inputs/X0_E1_0.npy $L/inputs/X0_8.npy
python3 -c "
import numpy as np, json
r = np.random.default_rng(20261207); X = np.ones((1024, 100), np.int8); X[:, 50:] = -1; X = r.permuted(X, axis=1); np.save('$L/inputs/X0_L10.npy', X)
json.dump(dict(alpha=-0.17, E=-49.7267, w=[1.0, 0.0], note='PLACEHOLDER for the timing probe only (B_0 constants not yet measured)'), open('$L/inputs/consts_placeholder_L10.json', 'w'))"
cp $C/r10_probe_pdb.sbatch $L/launch/
$E paderborn "mkdir -p $R/code/m1 $R/inputs $R/out"
rsync -a -e "$E" $C/{gradeL.py,gfmc_bL.py,pp2_lemmaL.py,gradeL_known.py,grade_hl.py,gfmc_b2.py,pp2_lemma.py,gfmc_aug8.py,gfmc_aug.py,grade_bare.py,r10_probe_pdb.sbatch} paderborn:$R/code/
rsync -a -e "$E" $M1/{gfmc_fn_lib.py,rbmpp_lib.py} paderborn:$R/code/m1/
rsync -a -e "$E" $L/inputs/ paderborn:$R/inputs/
$E paderborn "cd $R/code && sha256sum *.py m1/*.py" > $L/staged_sha_remote.txt; (cd $C && sha256sum gradeL.py gfmc_bL.py pp2_lemmaL.py gradeL_known.py grade_hl.py gfmc_b2.py pp2_lemma.py gfmc_aug8.py gfmc_aug.py grade_bare.py r10_probe_pdb.sbatch) > $L/staged_sha_local.txt
echo "STAGED $(date -Is) $(wc -l < $L/staged_sha_remote.txt) remote files"
