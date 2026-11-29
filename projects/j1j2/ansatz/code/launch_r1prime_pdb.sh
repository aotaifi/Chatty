#!/bin/bash
# R1' fit copy (b): Paderborn H100, default QoS cont (r1prime_pdb.sbatch: 08:00:00, fit_sec 25000).  PREPARED 2026-11-14, NOT SUBMITTED.  Run on th-ws-7010m51 (the PC2 VPN host); every ssh/rsync uses -o HostName=login4.
# Modes:  --dry     local part only, no ssh (placeholder sha; writes spec_r1prime.DRYRUN.json; cannot submit)
#         (none)    stage: needs pool.npz.sha256 from the gate + matching pool.npz (else REFUSED); local part + rsync of code / pool / theta / params to Paderborn (sha256-checked)
#         --test    stage + sbatch --test-only with the exact submit flags
#         --submit  stage + sbatch UNHELD + durable watcher (setsid, PPID 1, lswo_pdb_watch.sh -> job_finish.sh --wake none LAST) + job id record
# Env: R1P_QOS (default: none = account default cont; express_hpcalot: sacct 29.3 of 30 H100-h used in November (QoS cap 1800 min), pc2status shows a stale 0 of 20).  Spec = R1's spec_r1.json + registered diff only (r1prime_spec.py asserts it).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); export HERE; KIND=pdb
case "${1:-}" in --dry) MODE=dry;; --test) MODE=test;; --submit) MODE=submit;; "") MODE=stage;; *) echo "usage: $0 [--dry|--test|--submit]"; exit 1;; esac
source "$HERE/r1prime_lib.sh"
QOSF=; [ -n "${R1P_QOS:-}" ] && QOSF="--qos=$R1P_QOS"      # default: no --qos flag (the account default IS cont; PC2 asks not to request cont explicitly)
P=/scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6; D=$P/data/r1prime; CR=$P/codeR1P; RUNF=$P/runs/r1prime_fit_pdb
SSHO="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
rem() { $SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; $1"; }
[ -e "$RUN/job_id.txt" ] && [ "$MODE" != dry ] && r1p_die "$RUN/job_id.txt exists (already submitted)"
r1p_check_inputs
S=""; [ "$POOLREADY" = 1 ] || S=.DRYRUN
r1p_stage_local "$S" "$D/pool.npz" "$D/theta_warm_s307.npy" "$D/s306_params_final.npz" "$D/s307_params_final.npz"     # spec carries the REMOTE paths
r1p_brief
echo "staged locally $RUN (pool ${POOLSHA:0:12}); spec $SPECF"
[ "$MODE" = dry ] && { echo "DRY RUN (no ssh): nothing submittable until the pool gate writes pool.npz.sha256"; exit 0; }
chk() { l=$(sha256sum "$1" | cut -d' ' -f1); r=$(rem "sha256sum $2 2>/dev/null" | cut -d' ' -f1 || true)
  if [ "$l" != "$r" ]; then rsync -a -e "$SSHO" "$1" paderborn:$2; r=$(rem "sha256sum $2" | cut -d' ' -f1); fi
  [ "$l" = "$r" ] || { echo "sha256 mismatch $2"; exit 1; }; echo "input ok ${l:0:12} $2"; }
rem "mkdir -p $CR $D $RUNF/round_1"
for f in $CODEF; do chk "$RUN/code/$f" $CR/$f; done
rem "cd $CR && sha256sum $CODEF | sort" > "$RUN/code_sha256_remote.txt"; diff "$RUN/code_sha256.txt" "$RUN/code_sha256_remote.txt" > /dev/null || { echo "codeR1P sha256 differs from local"; exit 1; }
chk "$HERE/r1prime_pdb.sbatch" $P/r1prime_pdb.sbatch; chk "$POOL" $D/pool.npz; chk "$RUN/inputs/theta_warm_s307.npy" $D/theta_warm_s307.npy; chk $S306 $D/s306_params_final.npz; chk $S307 $D/s307_params_final.npz
cp "$POOLDIR/pool.npz.sha256" "$RUN/pool.npz.sha256"
rsync -a -e "$SSHO" "$SPECF" "$RUN/ANALYSIS_BRIEF.md" "$RUN/pool.npz.sha256" paderborn:$RUNF/; rem "cp $RUNF/spec_r1prime.json $RUNF/spec_r1prime.json.bak 2>/dev/null; true"
echo "staged Paderborn: code $CR, data $D, run $RUNF"
FL="--parsable --no-requeue $QOSF --job-name=pf_r1p --time=08:00:00 --output=$RUNF/slurm-%j.out"
if [ "$MODE" = test ]; then rem "sbatch --test-only $FL $P/r1prime_pdb.sbatch $RUNF" 2>&1; exit 0; fi
[ "$MODE" = submit ] || exit 0
OUTL=$(rem "sbatch $FL $P/r1prime_pdb.sbatch $RUNF" 2>/dev/null); JOB=${OUTL%%;*}
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo "$JOB" > "$RUN/job_id.txt"; echo "r1prime pdb fit $JOB qos ${R1P_QOS:-default(cont)} $(date -Is)" >> "$RB/job_ids.txt"
W=$(R1_REMRUN=$RUNF setsid nohup "$HERE/lswo_pdb_watch.sh" "$JOB" "$RUN" > "$RUN/watcher.log" 2>&1 < /dev/null & echo $!)   # subshell exits: orphan, PPID 1
 sleep 3; echo "$W" > "$RUN/watcher_pid.txt"
echo "job=$JOB run=$RUN watcher_pid=$W ppid=$(ps -o ppid= -p $W | tr -d ' ')"; rem "sacct -j $JOB -X -n -o JobID,JobName%20,State,Reason%30" 2>/dev/null || true
echo "owner wait (start as a background command, then end the turn):  until grep -q \"VERDICT job $JOB\" $DELTA; do sleep 120; done; grep \"VERDICT job $JOB\" $DELTA"
