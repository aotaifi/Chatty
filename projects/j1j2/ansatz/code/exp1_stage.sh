#!/bin/bash
# EXPERIMENT 1 ROUND-1 GATE: stage everything under /scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1 (code snapshot with sha256 list, inputs, X0, chains table, launchers, briefs) and sync the Paderborn side.  SUBMITS NOTHING.  Needs VPN for the sync.  usage: exp1_stage.sh [--no-remote]
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; X=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments; S1=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1
L=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r1; SSHO="ssh -o BatchMode=yes -o HostName=login4"
SHA=0ae7ca5b1f72a69bbf7cacd91177a26adbd69f45f565359b71454c5c87f0c355
mkdir -p $L/code/m1 $L/code/vmc $L/inputs $L/launch $L/consts $L/targets $L/fit $L/P0 $L/E1 $L/C0 $L/K
# code snapshot = the Kbase code list (git HEAD) + the experiment-1 files; m1/ and vmc/ (VMC moments estimator + its rbmpp_lib)
for f in $(cd /scratch/a/A.Otaifi/j1j2_runs/r8x8_Kbase/code && ls *.py); do cp $C/$f $L/code/$f; done
cp $C/exp1_*.py $C/Kbase_analyze.py $L/code/
cp $C/m1/*.py $L/code/m1/; cp $X/gfmc_fn_lattice/vmc_moments.py $X/rbmpp_6x6/rbmpp_lib.py $L/code/vmc/
(cd $L/code && sha256sum *.py > ../code_sha256.txt)
# inputs
cp /scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_01000.npz $L/inputs/params_S.npz; [ "$(sha256sum $L/inputs/params_S.npz | cut -d' ' -f1)" = $SHA ] || { echo "params_S sha mismatch"; exit 1; }
cp $S1/ts/inputs/theta_tail.npy $L/inputs/theta_tail.npy
cat > $L/inputs/consts_w.json <<J
{"alpha": -0.1754318714549749, "E": -31.915135844116154, "w": [-1.0, 0.0], "source": "PROVISIONAL placeholders for the modes that do not read alpha, E (P0, C0); w_S = -1 from the exp1_targets phase moments on the S pool subsample (checks/prelim_S/phase.json: w -1 + 1.2e-12 i, im_weight 5.6e-17)", "params": "params_01000.npz"}
J
/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python $C/exp1_make_x0.py $L/inputs
# chains table: name mode seed blocks burn maxsec M   (post-burn blocks per chain: P0 160 -> 640, E1 125 -> 500, C0 125 -> 500, K 170 -> 680)
{ echo "# EXPERIMENT 1 ROUND-1 GATE grades of S = rb8_prod params_01000 (4 chains per arm, one H100 each), two-swap f64, M 256, dtau 0.1; burn 20; fixed length (stop floor = blocks = ceiling); seeds 2101-2134 are fresh (not 301-308, 1121-1204, 1301-1304, 1401-1408); columns: name mode seed blocks burn maxsec M"
  for k in 0 1 2 3; do echo "P0_$k P0 $((2101 + k)) 160 20 1500 256"; done
  for k in 0 1 2 3; do echo "E1_$k E1 $((2111 + k)) 125 20 1900 256"; done
  for k in 0 1 2 3; do echo "C0_$k C0 $((2121 + k)) 125 20 1500 256"; done
  for k in 0 1 2 3; do echo "K_$k K $((2131 + k)) 170 20 2300 256"; done; } > $L/chains_exp1.txt
cp $C/exp1_consts_pdb.sbatch $C/exp1_targets_a40.sbatch $C/exp1_fit_a40.sbatch $L/launch/
for AW in P0:00:40:00 E1:00:50:00 C0:00:40:00 K:00:55:00; do A=${AW%%:*}; T=${AW#*:}; sed "s/^#SBATCH --time=.*/#SBATCH --time=$T/" $C/exp1_grade_pdb.sbatch > $L/launch/exp1_grade_${A}_pdb.sbatch; done   # per-arm walltime (preflight: launcher --time == brief WALLTIME)
rm -f $L/launch/exp1_grade_pdb.sbatch
python3 $C/exp1_briefs.py $L
(cd $L; sha256sum code/*.py code/m1/*.py code/vmc/*.py inputs/* chains_exp1.txt launch/*) > $L/sha256_local.txt
if [ "${1:-}" != "--no-remote" ]; then
  $SSHO paderborn "mkdir -p $R/code/m1 $R/code/vmc $R/inputs $R/jaxcache $R/run"
  rsync -a -e "$SSHO" $L/code/ paderborn:$R/code/; rsync -a -e "$SSHO" --exclude='consts_S.json' --exclude='c0_theta.npy' $L/inputs/ paderborn:$R/inputs/
  rsync -a -e "$SSHO" $L/chains_exp1.txt paderborn:$R/chains_exp1.txt; rsync -a -e "$SSHO" $L/launch/exp1_grade_*_pdb.sbatch $L/launch/exp1_consts_pdb.sbatch paderborn:$R/
  $SSHO paderborn "cd $R; sha256sum code/*.py code/m1/*.py code/vmc/*.py inputs/* chains_exp1.txt exp1_grade_*_pdb.sbatch exp1_consts_pdb.sbatch" > $L/sha256_remote.txt
  diff <(grep -E "code/|inputs/|chains_exp1|exp1_grade_|exp1_consts_pdb" $L/sha256_local.txt | sed 's#launch/##' | sort) <(sort $L/sha256_remote.txt) && echo "sha256 identical local/remote ($(wc -l < $L/sha256_remote.txt) files)"
fi
