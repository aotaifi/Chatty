#!/bin/bash
# EJ round on the theorie cluster: snapshot of the committed code + inputs into r8x8_stage1/EJ_theorie (pattern of K_theorie).  Local copy only; submits nothing.  usage: stage_ej_theorie.sh
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; B=$RUNS/EJ_theorie
TH=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/r1/fit/round_1/theta_tail.npy
[ "$(sha256sum $TH | cut -c1-8)" = cbeecc75 ] || { echo "theta_tail sha256 differs from cbeecc75"; exit 1; }
mkdir -p $B/code/m1 $B/inputs $B/jaxcache
for f in grade_hl.py grade_pp.py grade_bare.py gfmc_b2.py gfmc_aug8.py gfmc_aug.py pp2_lemma.py; do cp $C/$f $B/code/$f; done
cp $C/m1/gfmc_fn_lib.py $B/code/m1/gfmc_fn_lib.py
cp /scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz $B/inputs/params_final.npz; cp /scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/headline_p1/inputs/consts.json $B/inputs/consts.json; cp $TH $B/inputs/theta_tail.npy
cp $RUNS/x0/X0_EJ4_*.npy $RUNS/x0/X0_EJ13_*.npy $RUNS/x0/X0_B1_*.npy $RUNS/x0/X0_Eb13_*.npy $RUNS/x0/X0_Eb4_*.npy $B/inputs/
(cd $B/code; sha256sum *.py m1/*.py); (cd $B/inputs; sha256sum params_final.npz consts.json theta_tail.npy)
