# r1prime_lib.sh: shared by launch_r1prime_slice.sh and launch_r1prime_pdb.sh (source it).  Needs HERE (= ansatz/code dir), KIND (slice|pdb), MODE (dry|stage|test|submit).
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
J=/project/theorie/a/A.Otaifi/runs/j1j2; POOLDIR=${R1P_POOLDIR:-$J/pfaffian_8x8_s306/pool_comb/pool}; RB=${R1P_RB:-$J/r1prime_fit}; RUN=$RB/$KIND   # R1P_*: test hooks only
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md
SRCCODE=$HERE/simple; CODEF="b2_prep.py pool_fit.py pp2_lemma.py cx_lib.py rbmpp_lib.py"
THETA_SRC=$J/r1prime_prediction/B2_main/theta_warm_s307.npy
S306=/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s306/train/params_final.npz; S307=/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s307/train/params_final.npz
POOL=$POOLDIR/pool.npz
r1p_die() { echo "REFUSED: $*" >&2; exit 2; }
r1p_check_inputs() {   # code pins, input shas, pool gate
  "$PY" - "$SRCCODE" <<'PYC' || r1p_die "code or input pins differ (r1prime_spec.py)"
import sys, os; sys.path.insert(0, os.environ['HERE']); import r1prime_spec as R
d = sys.argv[1]
for f, h in dict(R.CODE_PINS, **{'b2_prep.py': R.B2_PIN, 'pp2_lemma.py': R.PP2_PIN}).items():
    assert R.sha(os.path.join(d, f)) == h, f'{f} differs from the pinned simple/ copy'
for p, h in ((R.THETA_SRC, R.THETA_SHA), (R.S306, R.S306_SHA), (R.S307, R.S307_SHA), (R.REF, R.REF_SHA), (R.PREP, R.PREP_SHA)): assert R.sha(p) == h, p
print('pins ok: code (simple/), theta_warm_s307, s306, s307, R1 spec, s307_prep spec')
PYC
  if [ -s "$POOLDIR/pool.npz.sha256" ] && [ -s "$POOL" ]; then
    POOLSHA=$(cut -d' ' -f1 "$POOLDIR/pool.npz.sha256"); h=$(sha256sum "$POOL" | cut -d' ' -f1)
    [ "$h" = "$POOLSHA" ] || r1p_die "pool.npz sha256 $h != $POOLDIR/pool.npz.sha256 ($POOLSHA)"
    POOLREADY=1
  else
    [ "$MODE" = dry ] || r1p_die "no $POOLDIR/pool.npz.sha256 (pool gate not passed yet); use --dry to check everything else"
    POOLSHA=PENDING_POOL_GATE; POOLREADY=0
  fi
  if [ "$POOLREADY" = 1 ]; then
    "$PY" - "$POOLDIR" "$POOLSHA" <<'PYS' || r1p_die "pool_summary.json does not match the registered R1' pool"
import json, sys, numpy as np
D, S = sys.argv[1:3]; s = json.load(open(f'{D}/pool_summary.json')); assert s['pool_sha256'] == S and s['K'] == 2 and s['betas'] == [1.0, 0.5, 0.25], 'summary'
assert s['decs_rel'] == list(range(-2, -10, -1)), s['decs_rel']; assert s['spec']['proj'] == 'simple' and s['spec']['EP'] == -31.925632 and s['spec']['c'] == 4.0 and s['spec']['f0'] == 1.22, s['spec']
assert all(s['counts'][str(d)]['train'] > 0 and s['counts'][str(d)]['heldout'] > 0 for d in s['decs_rel']), 'empty decade'
assert float(np.load(f'{D}/pool.npz')['med2lnB']) == float(s['med2lnB']); print('pool_summary ok: S', s['S'], 'med', s['med2lnB'])
PYS
  fi
}
r1p_stage_local() {    # code copy, theta copy, spec (+ diff assert), code_sha256.txt  in $RUN;  args: pool path, theta path, s306 path, s307 path, spec name suffix
  mkdir -p "$RUN/code" "$RUN/inputs"
  for f in $CODEF; do cp "$SRCCODE/$f" "$RUN/code/$f"; done
  ( cd "$RUN/code" && sha256sum $CODEF | sort ) > "$RUN/code_sha256.txt"
  ( cd "$SRCCODE" && sha256sum $CODEF | sort ) | diff - "$RUN/code_sha256.txt" > /dev/null || r1p_die "run-dir code copy differs from simple/"
  cp "$THETA_SRC" "$RUN/inputs/theta_warm_s307.npy"; [ "$(sha256sum "$RUN/inputs/theta_warm_s307.npy" | cut -d' ' -f1)" = "$(sha256sum "$THETA_SRC" | cut -d' ' -f1)" ] || r1p_die "theta copy"
  SPECF=$RUN/spec_r1prime$1.json
  PH=; [ "$POOLREADY" = 1 ] || PH=--placeholder
  "$PY" "$HERE/r1prime_spec.py" build "$KIND" "$2" "$POOLSHA" "$3" "$4" "$5" "$RUN/code" "$SPECF" $PH || r1p_die "spec build"
  "$PY" "$HERE/r1prime_spec.py" check "$SPECF" "$KIND" > "$RUN/spec_check.txt" 2>&1 || { cat "$RUN/spec_check.txt"; r1p_die "spec diff vs R1 not the registered one"; }   # the asserted diff
  tail -1 "$RUN/spec_check.txt"
}
r1p_brief() {          # writes $RUN/ANALYSIS_BRIEF.md
  local WHERE EXTRA
  if [ "$KIND" = slice ]; then
    WHERE="theorie cip a40-24gb slice, run dir $RUN (48 h wall, fit_sec 165000, jax 0.8.2 venv, memory fraction 0.85)"
    EXTRA="STEP-50 PROJECTION CHECK (this copy; the watcher writes $RUN/projection_step50.txt and a '[watcher]' line in delta_today.md at 50 steps): median s/step over steps 2..50 x 1500 against fit_sec 165000 s,
  i.e. the loop finishes only if s/step <= 110. Measured on the mini-pool 98.7 s/step clean (17951020), 183-216 s/step while the sibling slice ran a grade probe. OK -> nothing. ABOVE 110 -> the loop stops at
  fit_sec with done=false: report to the lead at once (the Paderborn copy decides the race); the lead, not the worker, decides on cutting or cancelling. Registered rule: if this copy finishes (or projects to finish)
  before the Paderborn copy starts, the lead asks the PI to cancel the pending Paderborn copy; if Paderborn starts first, both run."
  else
    WHERE="Paderborn gpu_h100, QoS cont (default), run dir $RUN local / remote $RUNF; 8 h wall, fit_sec 25000"
    EXTRA="STEP-50 CHECK (this copy): 'simple' (256 images) is NOT measured on the H100 (R1 translations 4.1 s/step; ~8 s/step if linear); the loop finishes only if s/step <= 16.7 (25000/1500). Read round_1/progress.txt (pulled by the watcher) at step 50.
  Registered rule: this copy is submitted UNHELD (a hold stops age-priority accrual); if the slice copy finishes or projects to finish before this copy starts, the lead asks the PI to cancel this pending copy; if this copy starts first, both run."
  fi
  cat > "$RUN/ANALYSIS_BRIEF.md" <<EOB
# R1' fit, copy '$KIND': $WHERE
Question: does the two-PP fit (R1's fitter, steps 1500, seed 1, damping schedule, stop rule) from warm start (ii) B = P_1 + lam P_2 (P_1 = s306, P_2 = s307's f with its RBM dropped, |lam P_2/P_1| median 0.05, lam real 0.0372 by the mean-phasor rule)
converge on the s306 combined pool ($POOL, sha ${POOLSHA:0:12}; labels T = sgn(B_0') |B_0'| e^{4 f_J}, 'fix', f0 1.22, E' = -0.498838 x 64, decades -2..-9, 'simple' projection)?  PLAN_pfaffian.md "R1' DESIGN FINAL", "R1' FIT PLACEMENT RULE".
REGISTERED RULE (lead 2026-11-13 07:05): two copies, same spec/seeds/start (slice $RB/slice, Paderborn $RB/pdb). The first copy to FINISH with done=true is R1''s fit; the other is not graded.
Files (per copy): round_1/pool_fit.json (curve, hist), round_1/progress.txt, round_1/theta_step{150..1350}.npy, round_1/theta_tail.npy (tail average: iterates 600,750,...,1350 + final 1500; the round's theta = R1''s fit),
  round_1/theta_bar.npy (mean of all saved iterates: not used), cx_r1.json (done flag, L_ho step 0 / final), spec_r1prime.json + spec_r1prime_diff_vs_R1.txt (asserted diff vs R1's spec_r1.json), run_metadata.txt, watcher_verdict.txt.
Spec diff vs R1 (asserted in the launcher by r1prime_spec.py): pool path + sha, proj 'simple', start-(ii) keys (warm_theta8 = inputs/theta_warm_s307.npy, warm_npz s306, lam, p2_* provenance), code pins (simple/), fit_sec.
Gate command (json/numpy only; quotable.py does not apply, no Monte Carlo): python3 $HERE/r1prime_fit_gate.py $RUN
  PASS = done true, steps 1500, no stop; L_ho falls from step 0; last 300 steps flat within flat_tol 0.02; theta_tail present.  Start check (CPU, before staging): L_ho step 0 = 0.4961 on r1prime_prediction B_pool (same HOB batch), lam = 0 reproduces s306's ln|B|.
Branches: gate PASS and no earlier done=true copy -> this copy is R1''s fit: report to the lead (theta_tail path, L_ho curve, s/step, wall); the grade job (R1' arm + attribution arm = the warm start, no fit + base re-run, burn 150, halves check) is the lead's go, not the worker's.
  PASS but the sibling already finished done=true earlier -> this copy is not graded: report only.
  Gate FAIL, FAILED, TIMEOUT, STALLED, DISAPPEARED -> report to the lead with the curve; the sibling copy continues; no resubmission without the lead.
  Not covered by the gate: per-decade held-out loss with decade -2 not an outlier (PLAN "pool used" condition): the lead's check on the winning copy.
  $EXTRA
EOB
}
