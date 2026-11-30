#!/bin/bash
# 8x8 stage 1: stage code + inputs + start walkers + chain tables on Paderborn (sha256 verified both sides).  usage: stage_s1.sh [ARM ...]  (arm S1 also stages code_s1, theta, X0_S1_*, grade_s1_s1.sbatch)   (no arm: code, inputs, all X0, launcher only)
# Remote base $R = /scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1 (own tree: headline_p1's $B/code is NOT touched).  Needs VPN up (paderborn/README.md).
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; H=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/headline_p1
RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1; SSHO="ssh -o BatchMode=yes -o HostName=login4"
rem() { $SSHO paderborn "$1"; }
rem "mkdir -p $R/code/m1 $R/inputs $R/jaxcache"
put() { l=$(sha256sum "$1" | cut -d' ' -f1); r=$(rem "sha256sum $2 2>/dev/null" | cut -d' ' -f1 || true)
  [ "$l" = "$r" ] || { rsync -a -e "$SSHO" "$1" paderborn:$2; r=$(rem "sha256sum $2" | cut -d' ' -f1); }
  [ "$l" = "$r" ] || { echo "sha mismatch $2"; exit 1; }; echo "${l:0:12} $2"; }
# base tree (K/P0/E1/E1n): skipped when the only arm is S1, so the code the running K job reads ($R/code, $R/inputs, grade_s1.sbatch) is never rewritten
if [ "$*" != S1 ]; then
for f in grade_hl.py grade_bare.py gfmc_b2.py gfmc_aug8.py gfmc_aug.py pp2_lemma.py; do put $C/$f $R/code/$f; done
put $C/m1/gfmc_fn_lib.py $R/code/m1/gfmc_fn_lib.py
put /scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz $R/inputs/params_final.npz
put $H/inputs/consts.json $R/inputs/consts.json
for f in $RUNS/x0/X0_*.npy; do put $f $R/inputs/$(basename $f); done
put $C/grade_s1.sbatch $R/grade_s1.sbatch
for a in "$@"; do put $RUNS/$a/chains_$a.txt $R/chains_$a.txt; done
fi
# ---- arm S1 (added 2026-11-30): NEW files only (the K tree $R/code, $R/inputs/{params_final,consts,X0_K..E1n}, $R/grade_s1.sbatch are not rewritten): $R/code_s1 (mode-S1 code), inputs/theta_last.npy (sha256 checked), inputs/X0_S1_*.npy, grade_s1_s1.sbatch
for a in "$@"; do if [ "$a" = S1 ]; then
  TH=$RUNS/S1/fit_lin_s1/theta_last.npy; [ "$(md5sum $TH | cut -c1-8)" = fc373d91 ] || { echo "theta md5 differs from fc373d91"; exit 1; }
  rem "mkdir -p $R/code_s1"
  for f in grade_hl.py grade_bare.py gfmc_b2.py gfmc_aug8.py gfmc_aug.py pp2_lemma.py s1_8x8_lib.py s1_weights.py; do put $C/$f $R/code_s1/$f; done
  put $TH $R/inputs/theta_last.npy
  for f in $RUNS/x0/X0_S1_*.npy; do put $f $R/inputs/$(basename $f); done
  put $C/grade_s1_s1.sbatch $R/grade_s1_s1.sbatch; put $RUNS/S1/chains_S1.txt $R/chains_S1.txt
  rem "$R/../venv_jax_0.8.2/bin/python -c 'import flax, jax; print(flax.__version__, jax.__version__)'"
fi; done
true
