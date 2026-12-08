#!/bin/bash
# Stage the 10x10 constants job and P0 pilot (no submission): code snapshot + inputs in the run folder (theorie variant runs there) and on Paderborn.
# usage: r10_poor_stage.sh     run folder /project/theorie/a/A.Otaifi/runs/j1j2/r10_poor, Paderborn copy /scratch/hpc-prf-ppdmrg/hpcalot/r10_poor
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; X=$C/../../experiments; L=/project/theorie/a/A.Otaifi/runs/j1j2/r10_poor
R=/scratch/hpc-prf-ppdmrg/hpcalot/r10_poor; E="ssh -o BatchMode=yes -o HostName=login4"
mkdir -p $L/code/m1 $L/inputs $L/launch $L/consts $L/pilot/out
cp $C/{gradeL.py,gfmc_bL.py,pp2_lemmaL.py,gradeL_known.py,gfmc_aug8.py,gfmc_aug.py,make_x0_L10.py,r10_consts_body.sh,r10_pilot_body.sh} $L/code/
cp $X/gfmc_fn_lattice/vmc_moments.py $X/rbmpp_6x6/rbmpp_lib.py $L/code/
cp $X/addon_10x10/m1_code/{gfmc_fn_lib.py,rbmpp_lib.py} $L/code/m1/
cp $C/r10_{consts,pilot}_{pdb,lmu}.sbatch $L/launch/
cp /scratch/a/A.Otaifi/rbmppL/prod/rbL10_prod/params_04150.npz $L/inputs/params_04150.npz
(cd $L/code && sha256sum *.py *.sh m1/*.py) > $L/code/SHA256SUMS.txt
$E paderborn "mkdir -p $R/code/m1 $R/inputs $R/consts $R/pilot/out"
rsync -a -e "$E" $L/code/ paderborn:$R/code/
rsync -a -e "$E" $L/inputs/ paderborn:$R/inputs/
rsync -a -e "$E" $L/launch/ paderborn:$R/launch/
$E paderborn "cd $R/code && sha256sum *.py *.sh m1/*.py" | diff - $L/code/SHA256SUMS.txt && echo "STAGED $(date -Is) local + Paderborn code identical ($(wc -l < $L/code/SHA256SUMS.txt) files)"
