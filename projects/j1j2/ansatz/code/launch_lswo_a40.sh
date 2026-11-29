#!/bin/bash
# L-SWO on one full theorie A40 (cip,inter; --gres=gpu:a40:1; wall 09:00:00); copy of launch_r1_a40.sh.  Default: STAGE ONLY.  --submit: sbatch, record job id, arm durable watcher
# (setsid, lswo_a40_watch.sh -> job_finish.sh --wake none).  Same fit as launch_lswo.sh (Paderborn copy); the ONLY spec differences: local paths and fit_sec 25200 (was 3600).
# Target T = pfaffian_lswo/target_la_T.npy (sha-checked).  Code af662d3 unchanged, must equal the R1 run's code_sha256.txt.  Sizing as R1 (A40 30 s/step: ~840 steps in fit_sec, ~7.7 h against 9 h wall).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
L=/project/theorie/a/A.Otaifi/Chatty/runs; R1L=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r1; LL=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_lswo
RUN=$LL/run_a40; SRC=$R1L/run     # SRC: R1 Paderborn run (code_sha256, spec base); spec target/fit_sec overwritten below
CODE="cx_r1.py cx_r1fit.py cx_lib.py rbmpp_lib.py"; FS=25200; TM=09:00:00
[ -e "$RUN/job_id.txt" ] && { echo "$RUN/job_id.txt exists: already submitted"; exit 1; }
mkdir -p "$RUN/code"
# 1. code from commit af662d3, pinned by sha256 (must equal the Paderborn run's code_sha256.txt)
for f in $CODE; do git -C "$HERE" show af662d3:projects/j1j2/ansatz/code/$f > "$RUN/code/$f"; done
( cd "$RUN/code" && sha256sum $CODE ) > "$RUN/code_sha256.txt"
diff "$RUN/code_sha256.txt" "$SRC/code_sha256.txt" || { echo "code sha256 differs from the Paderborn run"; exit 1; }
# 2. inputs: local originals, sha256 must equal the Paderborn copies recorded 2026-10-29
chk() { h=$(sha256sum "$1" | cut -d' ' -f1); [ "$h" = "$2" ] || { echo "sha256 mismatch $1"; exit 1; }; echo "input ok ${h:0:12} $1"; }
chk $LL/target_la_T.npy b37b2582310ddfaba817366dd18a04f5de5e0c7bd46f8b1b8f4ef0c8ea502850
chk /scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/s1.npy 69adeaca7c4603a21d15313c037c70d4c85b379a3fbe0341cacf7a264336d84a
chk /scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/theta.npy 481d40b63532a6d861fa879caca6c8f366a95d27424ae89bbacedfed10768473
chk $L/compress6/runs/o2b_17431886/round_1/spec_fit.json 3a89451e312a5f55fd2413a69d4d62665743a45707ac6ec692ee0b067615ec12
chk $L/rbmpp6/runs/rpT1_pp_17163493/params_final.npz e765e8fada11f3cc147c9d864c3720207cc022bb95275bc43318e5d41886b424
chk $L/rbmpp6/runs/rpTabPP_17164048/sym_tables_PP.npz d8a4e96c9a03b7ac18c0ef5bbaa9f4bcfe7632b34e01400cc2e6fb2f7253a934
chk $L/stall6/data/psi0_6x6_table.npz e2d0c838d7983f29e61805c9feef67d3aea24584058c2b703f9fbd8c5da1660d
chk $L/stall6/data/sym_tables.npz 1f8576537870f2737ad6200ea709da953fb214d3a24b65677efe8248254944d9
chk $L/stall6/csr/norb.npy 9f37ec985d777ec56bfe82e249d0b7a2601f1cee1d518fcfb08c0c8e5ecf5730
chk $L/compress6/runs/refresh_17409419/s2.npy fd4f1ef0638dc726f9652f81bbf5751eadc796601393fb4dddf5f1f031154451
for f in up_codes.npy up_inc.npy up_indices.npy meta.json; do [ -s $L/stall6/csr/$f ] || { echo "missing csr/$f"; exit 1; }; done
# 3. spec = Paderborn spec_r1.json with local paths and fit_sec only
python3 - "$SRC/spec_r1.json" "$RUN/spec_r1.json" "$FS" <<'PY'
import json, sys
src, dst, fs = sys.argv[1:4]; sp = json.load(open(src)); L = '/project/theorie/a/A.Otaifi/Chatty/runs'; R = '/scratch/a/A.Otaifi/ansatz_runs'
sp.update(refresh=f'{L}/compress6/runs/refresh_17409419', pp_params=f'{L}/rbmpp6/runs/rpT1_pp_17163493/params_final.npz',
          pp_table=f'{L}/rbmpp6/runs/rpTabPP_17164048/sym_tables_PP.npz', target_la=f'{R}/pfaffian_lswo/target_la_T.npy', sign_path=f'{R}/pfaffian_z/s1.npy',
          warm_theta=f'{R}/pfaffian_c/runs/c1_cplx_s1/round_1/theta.npy', o2b_fit_spec=f'{L}/compress6/runs/o2b_17431886/round_1/spec_fit.json', fit_sec=float(fs))
json.dump(sp, open(dst, 'w'), indent=1)
PY
# 4. brief
cat > "$RUN/ANALYSIS_BRIEF.md" <<EOB
# L-SWO fit on a full theorie A40 (run dir $RUN), PLAN_pfaffian.md "Label-free arm L-SWO" (projects/j1j2), sign s1 throughout
Race partner of the Paderborn copy ($LL/run); spec = R1's spec_r1.json ($SRC) with target_la = T and local paths, fit_sec 25200 (Paderborn 3600).  Race watcher keeps the first with a logged fit step.
Question: fit B = e^R x complex PP (real symmetric RBM alpha 4, no backflow; warm f = complex copy s1's f, RBM 0) to the target T = A_s1 e^{3.9 f_J[A_s1]}
(target_la_T.npy, E_FN[T,s1] = 1.0185e-5 per site, Z's c = 3.9); samples and bond weights come from T itself (no phi''); seed 1, max_steps 1100, test-C fit pipeline (GN/minSR, flatness rule).
Files: $RUN/cx_r1.json (fit: steps, converged, reason, median_sec_per_step, L_ho_curve, table_sec; err_by_decade; bond_error_total at s1),
  round_1/{cx_t1s.json, fit.log, progress.txt, theta.npy, la_table.npy}.
Gate (fit only; no Monte Carlo, quotable.py does not apply): python3 $HERE/r1_gate.py $RUN
  Physics gate = the CPU readout e(fit(T)) in PLAN "Label-free arm L-SWO": tau_J = e(fit(T)) - e(T), e(T) = 1.0185e-5, Delta_J = e(A) - e(T) = 1.485e-5;
  screen pass tau_J/Delta_J <= 0.5 (e(fit) <= 1.761e-5), kill >= 1 (e(fit) >= 2.503e-5); prediction e(fit) 1.9-2.1e-5.
Branches: FIT OK, FIT NOT OK, TIMEOUT, STALLED, FAILED -> next step: report to the angle lead (steps, converged, s/step, wall, A40-h, la_table path); the CPU readout is run by the lead.
  No resubmission without the lead.  The worker reports numbers to the lead only; the lead decides.
EOB
echo "staged $RUN; wall $TM fit_sec $FS max_steps 1100"
[ "${1:-}" = "--submit" ] || exit 0
JOB=$(sbatch --parsable --no-requeue --job-name=lswoa40 --time=$TM --output=$RUN/slurm-%j.out "$HERE/lswo_a40.sbatch" "$RUN")
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $JOB"; exit 1; }
echo "$JOB" > "$RUN/job_id.txt"
setsid nohup "$HERE/lswo_a40_watch.sh" "$JOB" "$RUN" > "$RUN/watcher.log" 2>&1 < /dev/null &
echo $! > "$RUN/watcher_pid.txt"
echo "job=$JOB run=$RUN watcher_pid=$(cat $RUN/watcher_pid.txt) ppid=$(ps -o ppid= -p $(cat $RUN/watcher_pid.txt))"
sacct -j $JOB -X -n -o State,Reason%30
