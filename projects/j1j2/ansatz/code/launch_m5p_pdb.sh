#!/bin/bash
# M5' (PLAN_pfaffian.md "M5'", lead GO 2026-11-04), Paderborn H100.  Adapted from launch_r6_pdb.sh (arm m5).  RUN ON th-ws-7010m51 ONLY (PC2 VPN client + setsid watchers).
# One PHASE per call (env M5P_PHASE): rel1 | rel2 | rel3 (RELAX, 1000 steps each, at most 3 = the first + at most twice more) | round (ROUND, 1500 steps).  Modes: (none) STAGE ONLY;
# --test: stage + `sbatch --test-only` with the exact submit flags; --submit: sbatch for real.
#   rel1 : warm = theta_4's PP block + fresh RBM 72x37 N(0, 0.003^2), seed 72 (the M5 init, rbm_init_* as pfaffian_r6/m5), target = theta_4's own table (c = 0 target, B_4),
#          max_steps = min_steps = 1000, no save_theta_at; table job: la table of the FINAL theta.npy (tab_rel).  fit_sec 8000 (H100 3.1 s/step measured in r6 M5), wall 03:00.
#   rel2/rel3 : same spec but warm = previous phase's theta_rel.npy (5256, no rbm_init keys), run only if e_rel of the previous phase > 1.25e-5.
#   round: warm = pfaffian_m5p/theta_rel.npy (accepted relaxed theta, written by m5p_gate.py accept), target = V's fixed-f_J T_5^b1 (pfaffian_v/target/target_T5_b1_sG.npy), 1500 steps,
#          save_theta_at 600..1350, theta_5 = mean of the 7 iterates, table tab_t5; fit_sec 16000, wall 05:00 (as r6 M5).
# Seeds (lead 2026-11-04): rel1 1, rel2 2, rel3 3, round 1.
# Spec = pfaffian_r6/m5/fit/spec_r1.json (cx_r1fit.py f1374bed, rbm_alpha 72, seed 1, window 3, o2b spec, s_G) with ONLY target_la, warm_theta, max_steps, fit_sec, fit_overrides changed; diff in $Q/spec_diff_<phase>*.txt.
# Jobs: fit pf_m5p_<phase> (r6_pdb.sbatch, unchanged, --qos cont) + table pf_m5pt_<phase> (m5p_pdb_tab.sbatch, 01:00, afterok).  Watchers: lswo_pdb_watch.sh (fit), r3_pdb_tab_watch.sh (tab), m5p_chain.sh <phase>.
set -euo pipefail
case "$(hostname -s)" in th-ws-7010m51) ;; *) echo "run launch_m5p_pdb.sh on th-ws-7010m51 (VPN host), not $(hostname -s)"; exit 1;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
PH=${M5P_PHASE:?set M5P_PHASE=rel1|rel2|rel3|round}
Q=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_m5p; Q6=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r6; R4=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r4; V=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_v
TH4=$R4/pdb_tabs/theta_4.npy; TH4SHA=3114250142513bce80f6d1436e0465a44d509cee13248903bf5ce64f9f4bc9b6
LA4=$R4/pdb_tabs/tab_t4/round_1/la_table.npy; LA4SHA=$(python3 -c "import json;print(json.load(open('$R4/readout/readout.json'))['tables']['theta_4']['sha256'])")
TB1=$V/target/target_T5_b1_sG.npy; TB1SHA=35ef133508403ddbdfd7e459fa690d348034e0af8ababaf28b9c92f9025c8e99
P=/scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6; D=$P/data; DM=$D/m5p; CR=$P/codeR6
SSHO="ssh -o BatchMode=yes -o HostName=login4 -o ControlMaster=auto -o ControlPath=/tmp/a.otaifi-cm-pdb-m5p -o ControlPersist=300"
rem() { $SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; $1"; }
MODE=${1:-stage}; QOS=cont; TMT=01:00:00
CODE="cx_r1.py cx_r1fit.py cx_lib.py rbmpp_lib.py"
NEW_R1FIT=f1374bed9c7529a53ea8d95177eb709f6a79c2fbd78906351a66c7f0319babc5
case $PH in
  rel1) WARM=$TH4; WARMSHA=$TH4SHA; TGT=$LA4; TGTSHA=$LA4SHA; TAG=rel; FSEC=8000; TMF=03:00:00; KIND=rel; RBMI=1;;
  rel2) WARM=$Q/rel1/tab/theta_rel.npy; TGT=$LA4; TGTSHA=$LA4SHA; TAG=rel; FSEC=8000; TMF=03:00:00; KIND=rel; RBMI=0;;
  rel3) WARM=$Q/rel2/tab/theta_rel.npy; TGT=$LA4; TGTSHA=$LA4SHA; TAG=rel; FSEC=8000; TMF=03:00:00; KIND=rel; RBMI=0;;
  round) WARM=$Q/theta_rel.npy; TGT=$TB1; TGTSHA=$TB1SHA; TAG=t5; FSEC=16000; TMF=05:00:00; KIND=round; RBMI=0;;
  *) echo "bad M5P_PHASE $PH"; exit 1;;
esac
[ -s "$WARM" ] || { echo "warm theta $WARM missing (phase $PH needs the previous phase's gate: m5p_gate.py rel/accept)"; exit 1; }
[ "$PH" = rel1 ] || WARMSHA=$(sha256sum $WARM | cut -d' ' -f1)
[ "$PH" != round ] || python3 - "$Q" <<'PY'
import json, sys, hashlib
Q = sys.argv[1]; a = json.load(open(f'{Q}/relax_accepted.json')); assert a['e_rel'] <= 1.25e-5 and hashlib.sha256(open(f'{Q}/theta_rel.npy','rb').read()).hexdigest() == a['theta_rel_sha256'], 'relax not accepted / theta_rel mismatch'
PY
[ "$(sha256sum $WARM | cut -d' ' -f1)" = "$WARMSHA" ] || { echo "warm sha mismatch"; exit 1; }
[ "$(sha256sum $TGT | cut -d' ' -f1)" = "$TGTSHA" ] || { echo "target sha mismatch $TGT"; exit 1; }
[ "$(sha256sum $TH4 | cut -d' ' -f1)" = "$TH4SHA" ] || { echo "theta_4 sha mismatch"; exit 1; }
[ "$(sha256sum $HERE/cx_r1fit.py | cut -d' ' -f1)" = "$NEW_R1FIT" ] || { echo "local cx_r1fit.py sha != $NEW_R1FIT"; exit 1; }
mkdir -p $Q/$PH/fit $Q/$PH/tab/tab_$TAG $Q/readout_$PH
python3 - "$Q" "$Q6" "$PH" "$KIND" "$TAG" "$P" "$D" "$DM" "$FSEC" "$RBMI" "$NEW_R1FIT" <<'PY'
import json, sys
Q, Q6, PH, KIND, TAG, P, D, DM, FSEC, RBMI, sha_fit = sys.argv[1:12]; RBMI = int(RBMI)
base = json.load(open(f'{Q6}/m5/fit/spec_r1.json')); sp = json.loads(json.dumps(base))
assert base['arm'] == 'rbmpp' and base['rbm_alpha'] == 72 and base['fit_overrides']['rbm_init_sigma'] == 0.003 and base['fit_overrides']['rbm_init_seed'] == 72 and base['fit_overrides']['seed'] == 1
assert base['code_sha256']['cx_r1fit.py'] == sha_fit and base['skip_efn'] and base['skip_fn_readouts']
sp['fit_sec'] = float(FSEC)
if KIND == 'rel':
    sp.update(target_la=f'{DM}/target_la_theta4.npy', warm_theta=(f'{D}/r5/theta_4.npy' if PH == 'rel1' else f'{DM}/warm_{PH}.npy'), max_steps=1000)
    ov = {'seed': {'rel1': 1, 'rel2': 2, 'rel3': 3}[PH], 'min_steps': 1000}
    if RBMI: ov.update(rbm_init_sigma=0.003, rbm_init_seed=72)
else:
    sp.update(target_la=f'{DM}/target_T5_b1_sG.npy', warm_theta=f'{DM}/warm_round.npy', max_steps=1500)
    ov = {'seed': 1, 'min_steps': 1500, 'save_theta_at': [600, 750, 900, 1050, 1200, 1350]}
sp['fit_overrides'] = ov
json.dump(sp, open(f'{Q}/{PH}/fit/spec_r1.json', 'w'), indent=1)
RT = f'{P}/runs/m5p_{PH}_tab'; th = f'{RT}/theta_{"rel" if TAG == "rel" else "5"}.npy'
t = json.loads(json.dumps(sp)); t.update(warm_theta=th, fit_sec=1.0, max_steps=0); t['fit_overrides'] = {'seed': sp['fit_overrides']['seed']}
json.dump(t, open(f'{Q}/{PH}/tab/tab_{TAG}/spec_r1.json', 'w'), indent=1)
PY
diff -u $Q6/m5/fit/spec_r1.json $Q/$PH/fit/spec_r1.json > $Q/spec_diff_$PH.txt || true; diff -u $Q6/m5/tab/tab_t5/spec_r1.json $Q/$PH/tab/tab_$TAG/spec_r1.json > $Q/spec_diff_${PH}_tab.txt || true
{ for f in $CODE; do sha256sum $HERE/$f | sed "s#  .*#  $f#"; done; } | sort > $Q/code_sha256.txt
chk() { l=$(sha256sum "$1" | cut -d' ' -f1); r=$(rem "sha256sum $2 2>/dev/null" | cut -d' ' -f1 || true)
  if [ "$l" != "$r" ]; then rsync -a -e "$SSHO" "$1" paderborn:$2; r=$(rem "sha256sum $2" | cut -d' ' -f1); fi
  [ "$l" = "$r" ] || { echo "sha256 mismatch $2"; exit 1; }; echo "input ok ${l:0:12} $2"; }
rem "mkdir -p $CR $DM"; for f in $CODE; do chk $HERE/$f $CR/$f; done
for f in st6_sector.py vit_dt.py; do chk /project/theorie/a/A.Otaifi/Chatty/runs/compress6/code/$f $CR/$f; done
rem "cd $CR && sha256sum $CODE" | sort > $Q/code_sha256_remote.txt; diff $Q/code_sha256.txt $Q/code_sha256_remote.txt > /dev/null || { echo "codeR6 sha256 differs from local pins"; exit 1; }
L=/project/theorie/a/A.Otaifi/Chatty/runs
chk $L/compress6/runs/o2b_17431886/round_1/spec_fit.json $D/o2b_r1/round_1_spec_fit.json
chk $L/rbmpp6/runs/rpT1_pp_17163493/params_final.npz $D/rpT1_pp_17163493/params_final.npz
chk $L/rbmpp6/runs/rpTabPP_17164048/sym_tables_PP.npz $D/rpTabPP_17164048/sym_tables_PP.npz
chk $L/stall6/data/psi0_6x6_table.npz $D/psi0_6x6_table.npz; chk $L/stall6/data/sym_tables.npz $D/sym_tables.npz; chk $L/stall6/csr/norb.npy $D/csr/norb.npy
chk $L/compress6/runs/refresh_17409419/s2.npy $D/refresh_17409419/s2.npy
rem "cd $D/csr; ls -l meta.json up_indices.npy up_codes.npy up_inc.npy" > /dev/null
chk /scratch/a/A.Otaifi/ansatz_runs/pfaffian_lswo2/s_G.npy $D/lswo2/s_G.npy
if [ $KIND = rel ]; then chk $TGT $DM/target_la_theta4.npy; else chk $TGT $DM/target_T5_b1_sG.npy; fi
[ $PH = rel1 ] && chk $TH4 $D/r5/theta_4.npy || chk $WARM $DM/warm_$PH.npy
RUNF=$P/runs/m5p_${PH}_fit; RUNT=$P/runs/m5p_${PH}_tab; rem "mkdir -p $RUNF $RUNT/tab_$TAG"
for K in fit tab; do [ $K = fit ] && { LOC=$Q/$PH/fit; REM=$RUNF; } || { LOC=$Q/$PH/tab; REM=$RUNT; }
  { echo "# M5' $PH Paderborn ($K job; remote $REM, local $LOC).  Full brief: $Q/ANALYSIS_BRIEF.md"; sed -n '2,$p' "$Q/ANALYSIS_BRIEF.md"; } > "$LOC/ANALYSIS_BRIEF.md"; rsync -a -e "$SSHO" "$LOC/ANALYSIS_BRIEF.md" paderborn:$REM/; done
rsync -a -e "$SSHO" "$Q/$PH/fit/spec_r1.json" paderborn:$RUNF/; rsync -a -e "$SSHO" "$Q/$PH/tab/tab_$TAG/spec_r1.json" paderborn:$RUNT/tab_$TAG/
mkdir -p $Q/readout_$PH; cp "$Q/ANALYSIS_BRIEF.md" "$Q/readout_$PH/ANALYSIS_BRIEF.md"
chk $HERE/r6_pdb.sbatch $P/r6_pdb.sbatch; chk $HERE/m5p_pdb_tab.sbatch $P/m5p_pdb_tab.sbatch
echo "staged Paderborn phase $PH: code $CR, data $DM, runs $RUNF $RUNT; local $Q/$PH/{fit,tab}; spec diffs $Q/spec_diff_${PH}*.txt"
fitf() { echo "--parsable --no-requeue --qos=$QOS --job-name=pf_m5p_$PH --time=$TMF --output=$RUNF/slurm-%j.out"; }
tabf() { echo "--parsable --no-requeue --qos=$QOS --job-name=pf_m5pt_$PH --time=$TMT --output=$RUNT/slurm-%j.out"; }
if [ "$MODE" = --test ]; then
  echo "--- test-only fit $PH"; rem "sbatch --test-only $(fitf) $P/r6_pdb.sbatch $RUNF" 2>&1
  echo "--- test-only tab $PH (no dependency)"; rem "sbatch --test-only $(tabf) $P/m5p_pdb_tab.sbatch $RUNT $RUNF $TAG" 2>&1
fi
[ "$MODE" = --submit ] || exit 0
[ -e "$Q/$PH/fit/job_id.txt" ] && { echo "$PH: $Q/$PH/fit/job_id.txt exists (already submitted)"; exit 1; }
[ -e "$Q/$PH/pdb_skip" ] && { echo "$PH: theorie race copy already won, Paderborn not submitted"; exit 0; }
OUTL=$(rem "sbatch $(fitf) $P/r6_pdb.sbatch $RUNF" 2>/dev/null); JOB=${OUTL%%;*}; [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed (fit): $OUTL"; exit 1; }
echo "$JOB" > "$Q/$PH/fit/job_id.txt"; echo "$PH fit $JOB $(date -Is)" >> "$Q/job_ids.txt"
R1_REMRUN=$RUNF setsid nohup "$HERE/lswo_pdb_watch.sh" "$JOB" "$Q/$PH/fit" > "$Q/$PH/fit/watcher.log" 2>&1 < /dev/null & echo "$!" > "$Q/$PH/fit/watcher_pid.txt"
OUTT=$(rem "sbatch $(tabf) --dependency=afterok:$JOB $P/m5p_pdb_tab.sbatch $RUNT $RUNF $TAG" 2>/dev/null); JT=${OUTT%%;*}; [[ "$JT" =~ ^[0-9]+$ ]] || { echo "sbatch failed (tab): $OUTT; fit $JOB already submitted"; exit 1; }
echo "$JT" > "$Q/$PH/tab/job_id.txt"; echo "$PH tab $JT afterok:$JOB $(date -Is)" >> "$Q/job_ids.txt"
R1_REMRUN=$RUNT R1_SUBS="tab_$TAG" setsid nohup "$HERE/r3_pdb_tab_watch.sh" "$JT" "$Q/$PH/tab" > "$Q/$PH/tab/watcher.log" 2>&1 < /dev/null & echo "$!" > "$Q/$PH/tab/watcher_pid.txt"
echo "$PH: fit=$JOB (watcher $(cat $Q/$PH/fit/watcher_pid.txt) ppid=$(ps -o ppid= -p $(cat $Q/$PH/fit/watcher_pid.txt))) tab=$JT (watcher $(cat $Q/$PH/tab/watcher_pid.txt) ppid=$(ps -o ppid= -p $(cat $Q/$PH/tab/watcher_pid.txt)))"
rem "sacct -u \$USER -S now-1hour -X -n -o JobID,JobName%20,State,Reason%30" 2>/dev/null || true
