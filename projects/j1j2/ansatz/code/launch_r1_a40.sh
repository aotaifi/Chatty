#!/bin/bash
# R1 on one full theorie A40 (cip,inter; --gres=gpu:a40:1; wall 09:00:00).  Default: STAGE ONLY.  --submit: sbatch, record job id, arm durable watcher
# (setsid, r1_a40_watch.sh -> job_finish.sh --wake none).  Same fit as launch_r1.sh (Paderborn job 4058165, untouched); the ONLY spec difference is fit_sec 25200 (was 3600).
# Sizing: A40 30 s/step (O2b job 17431886 full A40: 29.9 s/step, ppbf), fit_sec 25200 = ~840 steps, + table ~40 min + startup: ~7.7 h against 9 h wall.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
L=/project/theorie/a/A.Otaifi/Chatty/runs; R1L=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r1
RUN=$R1L/run_a40; SRC=$R1L/run
CODE="cx_r1.py cx_r1fit.py cx_lib.py rbmpp_lib.py"; FS=25200; TM=09:00:00
[ -e "$RUN/job_id.txt" ] && { echo "$RUN/job_id.txt exists: already submitted"; exit 1; }
mkdir -p "$RUN/code"
# 1. code from commit af662d3, pinned by sha256 (must equal the Paderborn run's code_sha256.txt)
for f in $CODE; do git -C "$HERE" show af662d3:projects/j1j2/ansatz/code/$f > "$RUN/code/$f"; done
( cd "$RUN/code" && sha256sum $CODE ) > "$RUN/code_sha256.txt"
diff "$RUN/code_sha256.txt" "$SRC/code_sha256.txt" || { echo "code sha256 differs from the Paderborn run"; exit 1; }
# 2. inputs: local originals, sha256 must equal the Paderborn copies recorded 2026-10-29
chk() { h=$(sha256sum "$1" | cut -d' ' -f1); [ "$h" = "$2" ] || { echo "sha256 mismatch $1"; exit 1; }; echo "input ok ${h:0:12} $1"; }
chk $R1L/target_la_s1.npy 83c234d82263241cdd7d9e9cfd91b7034ea6b49ecbc6af6ea0a694e3d8fe5cbb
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
          pp_table=f'{L}/rbmpp6/runs/rpTabPP_17164048/sym_tables_PP.npz', target_la=f'{R}/pfaffian_r1/target_la_s1.npy', sign_path=f'{R}/pfaffian_z/s1.npy',
          warm_theta=f'{R}/pfaffian_c/runs/c1_cplx_s1/round_1/theta.npy', o2b_fit_spec=f'{L}/compress6/runs/o2b_17431886/round_1/spec_fit.json', fit_sec=float(fs))
json.dump(sp, open(dst, 'w'), indent=1)
PY
# 4. brief
cat > "$RUN/ANALYSIS_BRIEF.md" <<EOB
# R1 fit on a full theorie A40 (run dir $RUN), PLAN_pfaffian.md "R1" (projects/j1j2), sign s1 throughout
Same fit as the Paderborn R1 (job 4058165, run $SRC, not touched). The ONLY spec difference from $SRC/spec_r1.json: fit_sec 25200 (Paderborn 3600), plus local paths.
Question: fit B_1 = e^R x complex PP (real symmetric RBM alpha 4, no backflow; warm f = complex copy s1's f, RBM 0) to phi'' = FN(A_s1, s1)
(target_la_s1.npy, E_FN[phi''] = 1.608e-5); seed 1, max_steps 1100, test-C fit pipeline (GN/minSR, flatness rule). No E_FN on the GPU.
Files: $RUN/cx_r1.json (fit: steps, converged, reason, median_sec_per_step, L_ho_curve, table_sec; err_by_decade; bond_error_total at s1),
  round_1/{cx_t1s.json, fit.log, progress.txt, theta.npy, la_table.npy}.
Gate (fit only; no Monte Carlo, quotable.py does not apply): python3 $HERE/r1_gate.py $RUN
Branches: FIT OK -> next step: report to the angle lead; the physics gate is the CPU readout at s1 in PLAN "R1" (E_FN[B_1] bare; c scan
  A_1' = B_1 e^{c f_J[B_1]}, c 0..6 refined to 0.1; zero-error reference phi'' e^{c f_J[phi'']}; tau/Delta <= 0.7 releases R2/R2c; kill of the
  class E_FN[B_1] > 4e-5 or tau_ref/Delta > 1). FIT NOT OK, TIMEOUT, STALLED, FAILED -> report to the angle lead; no resubmission without the lead.
Report: steps, converged or not, s/step, wall time, A40-h, la_table path. The worker reports numbers to the lead only; the lead decides.
EOB
echo "staged $RUN; wall $TM fit_sec $FS max_steps 1100"
[ "${1:-}" = "--submit" ] || exit 0
JOB=$(sbatch --parsable --no-requeue --time=$TM --output=$RUN/slurm-%j.out "$HERE/r1_a40.sbatch" "$RUN")
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $JOB"; exit 1; }
echo "$JOB" > "$RUN/job_id.txt"
setsid nohup "$HERE/r1_a40_watch.sh" "$JOB" "$RUN" > "$RUN/watcher.log" 2>&1 < /dev/null &
echo $! > "$RUN/watcher_pid.txt"
echo "job=$JOB run=$RUN watcher_pid=$(cat $RUN/watcher_pid.txt) ppid=$(ps -o ppid= -p $(cat $RUN/watcher_pid.txt))"
sacct -j $JOB -X -n -o State,Reason%30
