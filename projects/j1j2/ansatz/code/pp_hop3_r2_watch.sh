#!/bin/bash
# pp_hop3_r2_watch.sh R ARM JOB NUNITS : durable watcher of one Paderborn array job of the 8x8 round-2 grades.  R = local run dir (runs/j1j2/pp8_pure/r2_grades/<ARM>), ARM in {mom, loop, lan2},
# JOB = Paderborn array job id, NUNITS = array size (mom 4, chains 8).  Remote tree PR (default /scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/r2_grades), outputs in $PR/copies/pa40/<ARM>/.
# Each poll: remote sacct of the array tasks, rsync of the outputs into R (walkers.npy only at the end), per unit: done = last line of unit_done.txt has rc=0; a task that ended otherwise = dead;
# RUNNING with no new PROGRESS line for STALL_S = STALLED (task cancelled; only our own job).  ssh failures never count as an end or a stall.
# Stop rule (loop / lan2 only, once): when all 8 chains of BOTH arms (R/../loop, R/../lan2) have >= BURN+130 blocks in blocks.jsonl, the arm difference loop - lan2 of the first 130 post-burn blocks per chain
# is computed with tools/quotable.py diff (unpaired); if |D| > 3 sigma or sigma <= 1e-5 per site, the stop files $PR/stop_loop and $PR/stop_lan2 are created (every chain finishes its current block and writes
# its outputs); the decision and its reason go to <parent>/STOP_REASON.txt ('STOP_REASON: ...', written once).  A chain that runs to its ceiling logs 'STOP_REASON: ceiling' there as well.
# Final: when every unit is decided, full sync, R/watcher_verdict.txt, then tools/job_finish.sh --run R --job JOB --state COMPLETED|FAILED|STALLED|TIMEOUT|DISAPPEARED --wake none.
# Test hooks: FAKE_ST (cmd JOB UNIT -> state), FAKE_REM=1 (no ssh/rsync), NOCANCEL=1, NOFINISH=1, POLL, STALL_S, MAXPOLL, BURN.
R=$1; ARM=$2; JOB=$3; NU=$4; PAR=$(dirname $R); DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher.log
POLL=${POLL:-120}; STALL_S=${STALL_S:-1800}; MAXPOLL=${MAXPOLL:-6000}; BURN=${BURN:-30}; NB=${NB:-130}
PR=${PR:-/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/r2_grades}; SB=/opt/software/slurm/25.11.8-1/bin; T=/project/theorie/a/A.Otaifi/tools
EOPT="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
say() { echo "$(date -Is) $*" >> $LOG; }
rem() { [ -n "${FAKE_REM:-}" ] && return 1; timeout 120 $EOPT paderborn "export PATH=$SB:\$PATH; $1" 2>/dev/null; }
if [ $ARM = mom ]; then upath() { echo $R/part_$1; }; else upath() { echo $R/c$1; }; fi
progf() { if [ $ARM = mom ]; then echo $(upath $1)/px.log; else echo $(upath $1)/progress.txt; fi; }
echo $$ > $R/watcher_pid.txt; say "watcher start pid $$ arm $ARM job $JOB units $NU"
declare -A ST LASTN LASTT MISS DEAD; touch $R/dead.txt $R/winners.txt
fetch() { local u id s out
  for u in $(seq 0 $((NU - 1))); do ST[$u]=MISSING; done
  if [ -n "${FAKE_ST:-}" ]; then for u in $(seq 0 $((NU - 1))); do ST[$u]=$($FAKE_ST $JOB $u); done; return; fi
  out=$(rem "sacct -X -n -P -j $JOB -o JobID,State; echo END"); echo "$out" | grep -q '^END' || { for u in $(seq 0 $((NU - 1))); do ST[$u]=SSHFAIL; done; return; }
  while IFS='|' read -r id s; do s=${s%% *}; case "$id" in
    ${JOB}_\[*) for u in $(seq 0 $((NU - 1))); do ST[$u]=$s; done;;
    ${JOB}_*) u=${id#*_}; [[ "$u" =~ ^[0-9]+$ ]] && ST[$u]=$s;; esac; done <<< "$out"; }
sync_rem() { [ -n "${FAKE_REM:-}" ] && return 0; mkdir -p $R; timeout 900 rsync -a -e "$EOPT" --exclude walkers.npy --exclude 'jaxcache*' paderborn:$PR/copies/pa40/$ARM/ $R/ 2>/dev/null; }
done_ok() { tail -1 $(upath $1)/unit_done.txt 2>/dev/null | grep -q "UNIT_DONE what=$ARM idx=$1 rc=0 "; }
nprog() { grep -c PROGRESS $(progf $1) 2>/dev/null || echo 0; }
ended() { case "$1" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED) return 0;; *) return 1;; esac; }
nblocks() { cat $1/c$2/blocks.jsonl 2>/dev/null | wc -l; }
stop_check() {   # once per pair of arms
  [ $ARM = mom ] && return; [ -f $PAR/STOP_REASON.txt ] && return
  local j a n; for a in loop lan2; do for j in 0 1 2 3 4 5 6 7; do n=$(nblocks $PAR/$a $j); [ "${n:-0}" -ge $((BURN + NB)) ] || return; done; done
  local tmp; tmp=$(mktemp -d -p /dev/shm); python3 - $PAR $tmp $BURN $NB <<'PY' || { say "stop_check: series extraction failed"; rm -rf $tmp; return; }
import sys, json, numpy as np
par, tmp, burn, nb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for a in ('loop', 'lan2'):
    for j in range(8):
        e = [json.loads(l)['emix'] for l in open(f'{par}/{a}/c{j}/blocks.jsonl')][burn:burn + nb]; np.save(f'{tmp}/{a}_{j}.npy', np.array(e) / 64.0)
PY
  local out D S; out=$(python3 $T/quotable.py diff --a $tmp/loop_{0..7}.npy --b $tmp/lan2_{0..7}.npy 2>&1); rm -rf $tmp
  D=$(echo "$out" | grep -m1 '^  unpaired:' | sed -E 's/.*D = ([-+0-9.e]+) \+- ([-+0-9.e]+).*/\1/'); S=$(echo "$out" | grep -m1 '^  unpaired:' | sed -E 's/.*D = ([-+0-9.e]+) \+- ([-+0-9.e]+).*/\2/')
  [ -n "$D" ] && [ -n "$S" ] || { say "stop_check: could not parse diff output: $(echo "$out" | head -2)"; return; }
  local dec; dec=$(python3 -c "d=abs($D); s=$S; print('STOP' if (d>3*s or s<=1e-5) else 'CONTINUE', f'{d/s:.2f}')")
  ( set -o noclobber; echo "STOP_REASON: $( [ "${dec%% *}" = STOP ] && echo "check at all 16 chains >= $((BURN + NB)) blocks ($NB post-burn): loop - Lanczos D = $D +- $S per site (${dec##* } sigma), rule |D| > 3 sigma or sigma <= 1e-5: STOP, chains finish their current block" || echo "check at all 16 chains >= $((BURN + NB)) blocks: D = $D +- $S per site (${dec##* } sigma), rule not met: CONTINUE to the ceiling (260 post-burn blocks)")" > $PAR/STOP_REASON.txt ) 2>/dev/null || return
  say "stop_check: $(cat $PAR/STOP_REASON.txt)"
  if [ "${dec%% *}" = STOP ] && [ -z "${NOCANCEL:-}" ]; then rem "touch $PR/stop_loop $PR/stop_lan2" >/dev/null; say "stop files created"; fi
}
poll=0
while true; do
  poll=$((poll + 1)); fetch; sync_rem || say "sync failed"; [ $ARM != mom ] && stop_check; und=0; line=""
  for u in $(seq 0 $((NU - 1))); do
    s=${ST[$u]}; [ -n "${DEAD[$u]:-}" ] && { line="$line u$u=DEAD"; continue; }
    if done_ok $u && { [ "$s" = COMPLETED ] || [ -n "${FAKE_ST:-}" ]; }; then grep -q "^$u " $R/winners.txt || echo "$u pa40 ${JOB}_$u $(date -Is)" >> $R/winners.txt; line="$line u$u=ok"; continue; fi
    [ "$s" = SSHFAIL ] && { und=$((und + 1)); line="$line u$u=ssh"; continue; }
    if ended "$s"; then DEAD[$u]=$s; echo "pa40 $u $s $(date -Is)" >> $R/dead.txt; say "unit $u ended $s without UNIT_DONE rc=0"; line="$line u$u=DEAD"; continue; fi
    if [ "$s" = MISSING ]; then MISS[$u]=$(( ${MISS[$u]:-0} + 1 )); [ ${MISS[$u]} -ge 10 ] && { DEAD[$u]=DISAPPEARED; echo "pa40 $u DISAPPEARED $(date -Is)" >> $R/dead.txt; say "unit $u disappeared"; continue; }; und=$((und + 1)); continue; fi
    MISS[$u]=0; und=$((und + 1))
    if [ "$s" = RUNNING ]; then n=$(nprog $u); now=$(date +%s)
      if [ "${LASTN[$u]:-x}" != "$n" ]; then LASTN[$u]=$n; LASTT[$u]=$now
      elif [ $(( now - ${LASTT[$u]} )) -gt $STALL_S ]; then [ -z "${NOCANCEL:-}" ] && rem "scancel ${JOB}_$u" >/dev/null; DEAD[$u]=STALLED; echo "pa40 $u STALLED $(date -Is)" >> $R/dead.txt; say "unit $u STALLED, cancelled"; und=$((und - 1)); fi; fi
    line="$line u$u:${s:0:4}/$(nprog $u)"
  done
  say "poll $poll undecided $und |$line"
  [ $und = 0 ] && break
  [ $poll -ge $MAXPOLL ] && { say "MAXPOLL reached"; break; }
  sleep $POLL
done
# ---- final
nok=$(grep -c . $R/winners.txt); fin=COMPLETED
if [ -z "${FAKE_REM:-}" ]; then for i in 1 2 3 4 5; do timeout 900 rsync -a -e "$EOPT" --exclude 'jaxcache*' paderborn:$PR/copies/pa40/$ARM/ $R/ 2>/dev/null && break; sleep 60; done; fi
if [ $nok -lt $NU ]; then fin=FAILED; how=$(awk '{print $3}' $R/dead.txt | sort -u | tr '\n' ' '); case "$how" in "STALLED ") fin=STALLED;; "TIMEOUT ") fin=TIMEOUT;; "DISAPPEARED ") fin=DISAPPEARED;; esac; fi
if [ $ARM != mom ] && [ $fin = COMPLETED ] && [ ! -f $PAR/STOP_REASON.txt ]; then :; fi
if [ $ARM != mom ] && [ $fin = COMPLETED ]; then
  for j in $(seq 0 $((NU - 1))); do grep -q 'MAXSEC reached' $R/c$j/progress.txt 2>/dev/null && echo "c$j stopped_by_stopfile_or_wall" >> $R/stop_marks.txt; done
  if [ -f $R/stop_marks.txt ]; then echo "STOP_REASON: $(grep -c . $R/stop_marks.txt) of $NU chains of $ARM ended before the ceiling (stop file or wall); see $PAR/STOP_REASON.txt" > $R/STOP_REASON_$ARM.txt
  else echo "STOP_REASON: ceiling (all $NU chains of $ARM ran their 30 + 260 blocks)" > $R/STOP_REASON_$ARM.txt; fi; fi
echo "$fin units_ok=$nok/$NU" > $R/watcher_verdict.txt; say "final $fin ($nok/$NU units ok)"
[ -n "${NOFINISH:-}" ] && { echo "BRANCH $fin"; exit 0; }
$T/job_finish.sh --run $R --job $JOB --state $fin --delta $DELTA --wake none >> $LOG 2>&1
