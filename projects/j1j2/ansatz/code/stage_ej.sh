#!/bin/bash
# EJ round (arms EJ4, EJ13, B1, Eb13, Eb4): stage code_ej + inputs + start walkers + chain tables on Paderborn (sha256 verified both sides).  usage: stage_ej.sh ARM [ARM ...]
# NEW remote files only: $R/code_ej (grade_hl.py grade_pp.py grade_bare.py gfmc_b2.py gfmc_aug8.py gfmc_aug.py pp2_lemma.py), inputs/theta_tail.npy (sha256 cbeecc75 checked), inputs/X0_{EJ4,EJ13,B1}_*.npy, grade_s1_ej.sbatch, chains_ARM.txt.
# The K tree $R/code (incl. m1/), $R/code_s1, $R/inputs/{params_final,consts,X0_K..S1}, grade_s1.sbatch, grade_s1_s1.sbatch are NOT rewritten (m1/ and params_final/consts are READ by the EJ launcher).  Needs VPN up (paderborn/README.md).  NOT RUN by the worker that wrote it.
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1; SSHO="ssh -o BatchMode=yes -o HostName=login4"
TH=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/r1/fit/round_1/theta_tail.npy
rem() { $SSHO paderborn "$1"; }
put() { l=$(sha256sum "$1" | cut -d' ' -f1); r=$(rem "sha256sum $2 2>/dev/null" | cut -d' ' -f1 || true)
  [ "$l" = "$r" ] || { rsync -a -e "$SSHO" "$1" paderborn:$2; r=$(rem "sha256sum $2" | cut -d' ' -f1); }
  [ "$l" = "$r" ] || { echo "sha mismatch $2"; exit 1; }; echo "${l:0:12} $2"; }
[ "$(sha256sum $TH | cut -c1-8)" = cbeecc75 ] || { echo "theta_tail sha256 differs from cbeecc75"; exit 1; }
rem "test -f $R/code/m1/gfmc_fn_lib.py && test -f $R/inputs/params_final.npz && test -f $R/inputs/consts.json" || { echo "base tree missing: stage K first (stage_s1.sh)"; exit 1; }
rem "mkdir -p $R/code_ej $R/jaxcache"
for f in grade_hl.py grade_pp.py grade_bare.py gfmc_b2.py gfmc_aug8.py gfmc_aug.py pp2_lemma.py; do put $C/$f $R/code_ej/$f; done
put $TH $R/inputs/theta_tail.npy
for a in "$@"; do
  for f in $RUNS/x0/X0_${a}_*.npy; do put $f $R/inputs/$(basename $f); done
  put $RUNS/$a/chains_$a.txt $R/chains_$a.txt
done
put $C/grade_s1_ej.sbatch $R/grade_s1_ej.sbatch
rem "$R/../venv_jax_0.8.2/bin/python -c 'import flax, jax; print(flax.__version__, jax.__version__)'"
