#!/bin/bash
# pp8s_r2_watch.sh R : durable race watcher of the round-2 sign table (run dir R = runs/j1j2/pp8_pure/sign_r2).  Units K (array task 0), PP (task 1);
# placements in R/PLACEMENTS.txt ('<place> <arrayjob>'): small (theorie, copy R/copies/small) and pa40 (Paderborn, remote $PR/copies/pa40, synced to R/copies/pa40).
# Per unit the first copy COMPLETED with 'UNIT_DONE unit=<U> rc=0' wins (R/winners.txt) and the other copy is scancelled.  A copy is dead (R/dead.txt) when its task
# ended otherwise, when RUNNING with no new PROGRESS line for STALL_S (cancelled), or when missing for 10 polls.  Paderborn ssh failures never count as an end or stall.
# When both units are decided: winners copied to R/out/<U>; R/watcher_verdict.txt; tools/job_finish.sh --run R --job <small array id> --state ... --wake none.
# Test hooks: FAKE_ST (cmd PLACE JOB TASK -> state), FAKE_REM=1 (no ssh/rsync), NOCANCEL=1, FIN (job_finish path), DELTA, POLL, STALL_S, MAXPOLL.
R=$1; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; FIN=${FIN:-/project/theorie/a/A.Otaifi/tools/job_finish.sh}
LOG=$R/watcher.log; POLL=${POLL:-180}; STALL_S=${STALL_S:-3600}; MAXPOLL=${MAXPOLL:-2000}
PR=${PR:-/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sign_r2}; SB=/opt/software/slurm/25.11.8-1/bin
EOPT="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
say() { echo "$(date -Is) $*" >> $LOG; }
rem() { [ -n "${FAKE_REM:-}" ] && return 1; timeout 120 $EOPT paderborn "export PATH=$SB:\$PATH; $1" 2>/dev/null; }
declare -A JOB; while read -r p j; do [ -n "$p" ] && JOB[$p]=$j; done < <(grep -vE '^#|^$' $R/PLACEMENTS.txt)
PLACES="${!JOB[@]}"; UN=(K PP); say "watcher start pid $$ places: $(for p in $PLACES; do echo -n "$p=${JOB[$p]} "; done)"
touch $R/winners.txt $R/dead.txt
declare -A ST LASTN LASTT MISS
isrem() { [ "$1" = pa40 ]; }
fetch() {
  local p t id s src rout
  for p in $PLACES; do for t in 0 1; do ST[$p,$t]=MISSING; done; done
  if [ -n "${FAKE_ST:-}" ]; then for p in $PLACES; do for t in 0 1; do ST[$p,$t]=$($FAKE_ST $p ${JOB[$p]} $t); done; done; return; fi
  rout=""; if [ -n "${JOB[pa40]:-}" ]; then rout=$(rem "sacct -X -n -P -j ${JOB[pa40]} -o JobID,State; echo END"); echo "$rout" | grep -q '^END' || rout=SSHFAIL; fi
  for p in $PLACES; do
    if isrem $p; then [ "$rout" = SSHFAIL ] && { ST[$p,0]=SSHFAIL; ST[$p,1]=SSHFAIL; continue; }; src="$rout"; else src=$(sacct -X -n -P -j ${JOB[$p]} -o JobID,State 2>/dev/null); fi
    while IFS='|' read -r id s; do s=${s%% *}; case "$id" in
      ${JOB[$p]}_\[*) ST[$p,0]=$s; ST[$p,1]=$s;;
      ${JOB[$p]}_*) t=${id#*_}; [[ "$t" =~ ^[01]$ ]] && ST[$p,$t]=$s;;
    esac; done <<< "$src"
  done
}
sync_rem() { [ -n "${FAKE_REM:-}" ] && return 0; [ -n "${JOB[pa40]:-}" ] || return 0; mkdir -p $R/copies/pa40
  timeout 600 rsync -a -e "$EOPT" --exclude 'eval_r2_*.npz' paderborn:$PR/copies/pa40/ $R/copies/pa40/ 2>/dev/null; }
done_ok() { tail -1 $R/copies/$1/$2/unit_done.txt 2>/dev/null | grep -q "UNIT_DONE unit=$2 rc=0 "; }
nprog() { grep -c PROGRESS $R/copies/$1/$2/run.log 2>/dev/null || echo 0; }
winner() { awk -v u=$1 '$1==u {print $2; exit}' $R/winners.txt; }
isdead() { grep -q "^$1 $2 " $R/dead.txt; }
ended() { case "$1" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED) return 0;; *) return 1;; esac; }
live() { [ "$1" != MISSING ] && [ "$1" != SSHFAIL ] && ! ended "$1"; }
cancel() { [ -n "${NOCANCEL:-}" ] && { say "NOCANCEL $1 task $2"; return 0; }; if isrem $1; then rem "scancel ${JOB[$1]}_$2" >/dev/null; else scancel ${JOB[$1]}_$2; fi; say "scancel $1 ${JOB[$1]}_$2"; }
poll=0; stalled=0
while true; do
  poll=$((poll + 1)); fetch; sync_rem || say "Paderborn sync failed"; und=0; line=""
  for t in 0 1; do u=${UN[$t]}; w=$(winner $u)
    if [ -z "$w" ]; then
      for p in $PLACES; do s=${ST[$p,$t]}; isdead $p $u && continue
        if [ "$s" = COMPLETED ] && done_ok $p $u; then echo "$u $p ${JOB[$p]}_$t $(date -Is)" >> $R/winners.txt; say "unit $u winner $p"; w=$p; break; fi
        [ "$s" = SSHFAIL ] && continue
        if ended "$s"; then echo "$p $u $s $(date -Is)" >> $R/dead.txt; say "copy $p unit $u ended $s (no win)"; continue; fi
        if [ "$s" = MISSING ]; then MISS[$p,$t]=$(( ${MISS[$p,$t]:-0} + 1 )); [ ${MISS[$p,$t]} -ge 10 ] && { echo "$p $u DISAPPEARED $(date -Is)" >> $R/dead.txt; say "copy $p unit $u disappeared"; }; continue; fi
        MISS[$p,$t]=0
        if [ "$s" = RUNNING ]; then n=$(nprog $p $u); now=$(date +%s)
          if [ "${LASTN[$p,$t]:-x}" != "$n" ]; then LASTN[$p,$t]=$n; LASTT[$p,$t]=$now
          elif [ $(( now - ${LASTT[$p,$t]} )) -gt $STALL_S ]; then cancel $p $t; echo "$p $u STALLED $(date -Is)" >> $R/dead.txt; say "copy $p unit $u STALLED, cancelled"; stalled=1; fi; fi
      done
    fi
    if [ -n "$w" ]; then line="$line $u=$w"; for p in $PLACES; do [ $p != $w ] && ! isdead $p $u && live "${ST[$p,$t]}" && { cancel $p $t; echo "$p $u LOST $(date -Is)" >> $R/dead.txt; }; done; continue; fi
    alive=0; for p in $PLACES; do isdead $p $u || alive=1; done
    if [ $alive = 1 ]; then und=$((und + 1)); line="$line $u:$(for p in $PLACES; do echo -n "$p=${ST[$p,$t]}/$(nprog $p $u),"; done)"; else line="$line $u=DEAD"; fi
  done
  say "poll $poll undecided $und |$line"
  [ $und = 0 ] && break
  [ $poll -ge $MAXPOLL ] && { say "MAXPOLL reached"; break; }
  sleep $POLL
done
for t in 0 1; do w=$(winner ${UN[$t]}); [ -n "$w" ] || continue; for p in $PLACES; do [ $p != $w ] && isrem $p && cancel $p $t; done; done   # loser copies on Paderborn (best effort; harmless if ended)
nwin=0; mkdir -p $R/out
for u in K PP; do w=$(winner $u); [ -z "$w" ] && continue; nwin=$((nwin + 1))
  if isrem $w && [ -z "${FAKE_REM:-}" ]; then for i in 1 2 3 4 5; do timeout 900 rsync -a -e "$EOPT" paderborn:$PR/copies/pa40/$u/ $R/copies/pa40/$u/ && break; sleep 120; done; fi
  rm -rf $R/out/$u; cp -a $R/copies/$w/$u $R/out/$u; echo "$u $w" >> $R/out/WINNERS.txt
done
if [ $nwin = 2 ]; then state=COMPLETED; elif [ $stalled = 1 ]; then state=STALLED; elif grep -q DISAPPEARED $R/dead.txt; then state=DISAPPEARED; elif grep -q TIMEOUT $R/dead.txt; then state=TIMEOUT; else state=FAILED; fi
echo "$state wins $nwin $(date -Is)" > $R/watcher_verdict.txt; say "final $state wins $nwin"
exec "$FIN" --run "$R" --job "${JOB[small]}" --state "$state" --delta "$DELTA" --wake none
