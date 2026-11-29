#!/bin/bash
# R1'' fit (PLAN_pfaffian.md "R1'' REGISTRATION"): Paderborn H100 gpu_h100, default QoS (NO --qos flag).  Copy of launch_r1prime_pdb.sh.  STAGED 2026-11-16, NOT SUBMITTED.
# Run on th-ws-7010m51 (the PC2 VPN host); every ssh/rsync uses -o HostName=login4.
# Modes:  --dry     local part only, no ssh: code copy (trustr/), spec (r1pp_spec.py: R1''s spec + tr_tau 0.5 + code pins, asserted), brief; PRINTS THE SPEC DIFF vs R1'
#         (none)    stage: local part + rsync of code (codeR1PP), sbatch and spec to Paderborn (sha256-checked); the pool / theta / s306 / s307 already sit in data/r1prime (R1'), sha-checked
#         --test    stage + sbatch --test-only with the exact submit flags
#         --submit  REFUSED unless $RUN/LEAD_OK exists; stage + sbatch UNHELD + durable watcher (setsid, PPID 1, lswo_pdb_watch.sh -> job_finish.sh --wake none LAST) + job id record
# R1PP_PROBE=1 (env): the SHORT GPU PROBE instead (lead 2026-11-16: tune mu, ~50 steps): run dir r1pp_fit/probe, remote runs/r1pp_probe_pdb, spec built with r1pp_spec.py --probe
#   (max_steps 60, no saves; R1PP_MU_FAC=x adds tr_mu_fac), --time 01:00:00, job pf_r1pp_probe; same modes and the same LEAD_OK guard (in the probe dir).
# Run dir (small files only): /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/pdb ; remote run dir (Paderborn scratch; holds tr_lnB0.npz, 51 MB): $P/runs/r1pp_fit_pdb
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in --dry) MODE=dry;; --test) MODE=test;; --submit) MODE=submit;; "") MODE=stage;; *) echo "usage: $0 [--dry|--test|--submit]"; exit 1;; esac
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
J=/project/theorie/a/A.Otaifi/runs/j1j2; RB=$J/r1pp_fit; RUN=$RB/pdb; R1P=$J/r1prime_fit/pdb
PROBE=${R1PP_PROBE:-0}; SPF=; TIME=08:00:00; JN=pf_r1pp; RTAG=r1pp_fit_pdb
[ "$PROBE" = 1 ] && { RUN=$RB/probe; SPF=--probe; TIME=01:00:00; JN=pf_r1pp_probe; RTAG=r1pp_probe_pdb; }
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md
SRCCODE=$HERE/trustr; CODEF="b2_prep.py pool_fit.py pp2_lemma.py cx_lib.py rbmpp_lib.py"
POOL=$J/pfaffian_8x8_s306/pool_comb/pool/pool.npz; THETA=$R1P/inputs/theta_warm_s307.npy
S306=/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s306/train/params_final.npz; S307=/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s307/train/params_final.npz
P=/scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6; D=$P/data/r1prime; CR=$P/codeR1PP; RUNF=$P/runs/$RTAG
SSHO="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
rem() { $SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; $1"; }
die() { echo "REFUSED: $*" >&2; exit 2; }
[ -e "$RUN/job_id.txt" ] && [ "$MODE" != dry ] && die "$RUN/job_id.txt exists (already submitted)"
[ "$MODE" = submit ] && [ ! -f "$RUN/LEAD_OK" ] && die "no $RUN/LEAD_OK (the lead's go)"
# ---- local part: code copy + pins, inputs, spec, brief
mkdir -p "$RUN/code" "$RUN/inputs" "$RUN/round_1"
for f in $CODEF; do cp "$SRCCODE/$f" "$RUN/code/$f"; done
( cd "$RUN/code" && sha256sum $CODEF | sort ) > "$RUN/code_sha256.txt"
( cd "$SRCCODE" && sha256sum $CODEF | sort ) | diff - "$RUN/code_sha256.txt" > /dev/null || die "run-dir code copy differs from trustr/"
for f in b2_prep.py pp2_lemma.py cx_lib.py rbmpp_lib.py; do [ "$(sha256sum "$RUN/code/$f" | cut -d' ' -f1)" = "$(grep " $f\$" "$R1P/code_sha256.txt" | cut -d' ' -f1)" ] || die "$f differs from R1''s code"; done
echo "code: trustr/ copy; pool_fit.py $(sha256sum "$RUN/code/pool_fit.py" | cut -c1-12) (R1' $(grep ' pool_fit.py$' "$R1P/code_sha256.txt" | cut -c1-12)); b2_prep/pp2_lemma/cx_lib/rbmpp_lib identical to R1''s"
cp "$THETA" "$RUN/inputs/theta_warm_s307.npy"
[ "$(sha256sum "$RUN/inputs/theta_warm_s307.npy" | cut -d' ' -f1)" = 0b262f6eed6641fbc5ec7df5a2bad701039708553956989e54e4cec62ce1c8d3 ] || die "theta_warm_s307 sha"
SPECF=$RUN/spec_r1pp.json
"$PY" "$HERE/r1pp_spec.py" build "$RUN/code" "$SPECF" $SPF > "$RUN/spec_build.txt" || { cat "$RUN/spec_build.txt"; die "spec build"; }
"$PY" "$HERE/r1pp_spec.py" check "$SPECF" > "$RUN/spec_check.txt" 2>&1 || { cat "$RUN/spec_check.txt"; die "spec diff vs R1' not the registered one"; }
MS=$(grep -o '"max_steps": [0-9]*' "$SPECF" | grep -o '[0-9]*$'); if [ "$PROBE" = 1 ]; then [ "$MS" = 60 ] || die "probe spec max_steps $MS"; else [ "$MS" = 1500 ] || die "production spec max_steps $MS"; fi
echo "=== SPEC DIFF vs R1' ($R1P/spec_r1prime.json; asserted by r1pp_spec.py: only tr_tau, tr_logbound, tr_backtrack + code pins) ==="; cat "$RUN/spec_r1pp_diff_vs_R1prime.txt"; tail -1 "$RUN/spec_check.txt"
echo "=== sbatch diff vs R1' (r1prime_pdb.sbatch -> r1pp_pdb.sbatch) ==="; diff "$HERE/r1prime_pdb.sbatch" "$HERE/r1pp_pdb.sbatch" || true
POOLSHA=$(grep -o '"pool_sha256": "[0-9a-f]*"' "$SPECF" | cut -d'"' -f4)
BR=$HERE/r1pp_ANALYSIS_BRIEF.md; [ "$PROBE" = 1 ] && BR=$HERE/r1pp_probe_ANALYSIS_BRIEF.md; [ -f "$BR" ] || die "no $BR"; cp "$BR" "$RUN/ANALYSIS_BRIEF.md"
echo "staged locally $RUN (pool ${POOLSHA:0:12}); spec $SPECF; brief $RUN/ANALYSIS_BRIEF.md"
[ "$MODE" = dry ] && { echo "DRY RUN (no ssh, nothing submitted)"; exit 0; }
# ---- remote staging (sha256-checked both sides)
chk() { l=$(sha256sum "$1" | cut -d' ' -f1); r=$(rem "sha256sum $2 2>/dev/null" | cut -d' ' -f1 || true)
  if [ "$l" != "$r" ]; then rsync -a -e "$SSHO" "$1" paderborn:$2; r=$(rem "sha256sum $2" | cut -d' ' -f1); fi
  [ "$l" = "$r" ] || { echo "sha256 mismatch $2"; exit 1; }; echo "input ok ${l:0:12} $2"; }
rem "mkdir -p $CR $D $RUNF/round_1"
for f in $CODEF; do chk "$RUN/code/$f" $CR/$f; done
rem "cd $CR && sha256sum $CODEF | sort" > "$RUN/code_sha256_remote.txt"; diff "$RUN/code_sha256.txt" "$RUN/code_sha256_remote.txt" > /dev/null || { echo "codeR1PP sha256 differs from local"; exit 1; }
chk "$HERE/r1pp_pdb.sbatch" $P/r1pp_pdb.sbatch; chk "$POOL" $D/pool.npz; chk "$RUN/inputs/theta_warm_s307.npy" $D/theta_warm_s307.npy; chk $S306 $D/s306_params_final.npz; chk $S307 $D/s307_params_final.npz
[ "$(rem "sha256sum $D/pool.npz" | cut -d' ' -f1)" = "$POOLSHA" ] || die "remote pool sha != spec pool_sha256"
rsync -a -e "$SSHO" "$SPECF" "$RUN/ANALYSIS_BRIEF.md" paderborn:$RUNF/; rem "cp $RUNF/spec_r1pp.json $RUNF/spec_r1pp.json.bak"
echo "staged Paderborn: code $CR, data $D, run $RUNF"
FL="--parsable --no-requeue --job-name=$JN --time=$TIME --output=$RUNF/slurm-%j.out"
if [ "$MODE" = test ]; then rem "sbatch --test-only $FL $P/r1pp_pdb.sbatch $RUNF" 2>&1; exit 0; fi
[ "$MODE" = submit ] || exit 0
OUTL=$(rem "sbatch $FL $P/r1pp_pdb.sbatch $RUNF" 2>/dev/null); JOB=${OUTL%%;*}
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo "$JOB" > "$RUN/job_id.txt"; echo "r1pp pdb $( [ "$PROBE" = 1 ] && echo probe || echo fit ) $JOB qos default $(date -Is)" >> "$RB/job_ids.txt"
W=$(R1_REMRUN=$RUNF setsid nohup "$HERE/lswo_pdb_watch.sh" "$JOB" "$RUN" > "$RUN/watcher.log" 2>&1 < /dev/null & echo $!)   # subshell exits: orphan, PPID 1
sleep 3; echo "$W" > "$RUN/watcher_pid.txt"
echo "job=$JOB run=$RUN watcher_pid=$W ppid=$(ps -o ppid= -p $W | tr -d ' ')"; rem "sacct -j $JOB -X -n -o JobID,JobName%20,State,Reason%30" 2>/dev/null || true
echo "owner wait (start as a background command, then end the turn):  until grep -q \"VERDICT job $JOB\" $DELTA; do sleep 120; done; grep \"VERDICT job $JOB\" $DELTA"
