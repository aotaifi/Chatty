#!/bin/bash
# R1' fit copy (a): theorie cip a40-24gb slice (r1prime_slice.sbatch: 48 h, fit_sec 165000, jax 0.8.2 venv, memory fraction 0.85).  PREPARED 2026-11-14, NOT SUBMITTED.
# Modes:  --dry     everything except the pool gate (placeholder sha; writes spec_r1prime.DRYRUN.json; cannot submit)
#         (none)    stage: needs pool_comb/pool/pool.npz.sha256 (written by the gate) and matching pool.npz, else REFUSED; writes spec_r1prime.json, ANALYSIS_BRIEF.md
#         --test    stage + sbatch --test-only with the exact submit flags
#         --submit  stage + sbatch + durable watcher (setsid, PPID 1, r1prime_slice_watch.sh -> job_finish.sh --wake none LAST) + job id record
# Registered design: PLAN_pfaffian.md "R1' DESIGN FINAL", "R1' FIT PLACEMENT RULE".  Spec = R1's spec_r1.json + registered diff only (asserted by r1prime_spec.py).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); export HERE; KIND=slice
case "${1:-}" in --dry) MODE=dry;; --test) MODE=test;; --submit) MODE=submit;; "") MODE=stage;; *) echo "usage: $0 [--dry|--test|--submit]"; exit 1;; esac
source "$HERE/r1prime_lib.sh"
[ -e "$RUN/job_id.txt" ] && [ "$MODE" != dry ] && r1p_die "$RUN/job_id.txt exists (already submitted)"
r1p_check_inputs
S=""; [ "$POOLREADY" = 1 ] || S=.DRYRUN
r1p_stage_local "$S" "$POOL" "$RUN/inputs/theta_warm_s307.npy" "$S306" "$S307"
r1p_brief
echo "staged $RUN (pool ${POOLSHA:0:12}); spec $SPECF; diff $RUN/spec_r1prime${S}_diff_vs_R1.txt"
[ "$MODE" = dry ] && { echo "DRY RUN: nothing submittable until the pool gate writes pool.npz.sha256"; exit 0; }
FL="--parsable --no-requeue --time=48:00:00 --output=$RUN/slurm-%j.out"
if [ "$MODE" = test ]; then sbatch --test-only $FL "$HERE/r1prime_slice.sbatch" "$RUN"; exit 0; fi
[ "$MODE" = submit ] || exit 0
JOB=$(sbatch $FL "$HERE/r1prime_slice.sbatch" "$RUN")
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $JOB"; exit 1; }
echo "$JOB" > "$RUN/job_id.txt"
W=$(setsid nohup "$HERE/r1prime_slice_watch.sh" "$JOB" "$RUN" > "$RUN/watcher.log" 2>&1 < /dev/null & echo $!)   # subshell exits: orphan, PPID 1
 sleep 3; echo "$W" > "$RUN/watcher_pid.txt"
echo "job=$JOB run=$RUN watcher_pid=$W ppid=$(ps -o ppid= -p $W | tr -d ' ')"; sacct -j "$JOB" -X -n -o State,Reason%30
echo "owner wait (start as a background command, then end the turn):  until grep -q \"VERDICT job $JOB\" $DELTA; do sleep 120; done; grep \"VERDICT job $JOB\" $DELTA"
