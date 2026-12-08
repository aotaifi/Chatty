#!/bin/bash
# pp8s_watch.sh R : race + follow watcher of the pure-PP 8x8 stage A (run dir R = runs/j1j2/pp8_pure/stageA). Durable (setsid), re-armable (code/arm_watcher.sh):
# all state is re-derived every poll from Slurm and the copies' files; decided winners persist in R/winners.txt, dead copies in R/dead.txt.
# Work units 0..8 (code/pp8s_unit.sh), each submitted as one array task on up to four placements, job ids in R/PLACEMENTS.txt ('<place> <arrayjob>'):
#   cip (theorie GPU, local copy R/copies/cip), cpu (theorie CPU, R/copies/cpu), pa40 / ph100 (Paderborn, remote $PR/copies/<place>, synced to R/copies/<place>).
# Per unit: the first copy COMPLETED with 'UNIT_DONE ... rc=0' wins; the unit's other copies (ours) are scancelled. A copy is dead when its task ended otherwise,
# when it is RUNNING with no new PROGRESS line for STALL_S (cancelled, logged STALLED), or when its task is missing for 10 polls. A unit fails when all its copies are dead.
# When every unit is decided: final sync of Paderborn winners, assembly R/grade/{P0,X1}/<name>, R/grade/grade_done.txt, R/signB; R/watcher_verdict.txt;
# then tools/job_finish.sh --run R --job <cip array id> --state COMPLETED|FAILED|STALLED|DISAPPEARED --wake none.  Paderborn ssh failures never count as an end or a stall.
# Test hooks: FAKE_ST (cmd PLACE JOB UNIT -> state), FAKE_REM=1 (no ssh/rsync), NOCANCEL=1, NOFINISH=1, POLL, STALL_S, MAXPOLL.
R=$1; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher.log; POLL=${POLL:-180}; STALL_S=${STALL_S:-3600}; MAXPOLL=${MAXPOLL:-4000}
PR=${PR:-/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/stageA}; SB=/opt/software/slurm/25.11.8-1/bin; T=/project/theorie/a/A.Otaifi/tools; UNITS="0 1 2 3 4 5 6 7 8"
EOPT="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
say() { echo "$(date -Is) $*" >> $LOG; }
rem() { [ -n "${FAKE_REM:-}" ] && return 1; timeout 120 $EOPT paderborn "export PATH=$SB:\$PATH; $1" 2>/dev/null; }
declare -A JOB; while read -r p j; do [ -n "$p" ] && JOB[$p]=$j; done < <(grep -vE '^#|^$' $R/PLACEMENTS.txt)
PLACES="${!JOB[@]}"; say "watcher start pid $$ places: $(for p in $PLACES; do echo -n "$p=${JOB[$p]} "; done)"
touch $R/winners.txt $R/dead.txt
declare -A ST LASTN LASTT MISS
remote_place() { [ "$1" = pa40 ] || [ "$1" = ph100 ]; }
fetch_states() {   # fills ST[place,unit]; Paderborn: SSHFAIL on failure
  local p u line id s
  for p in $PLACES; do for u in $UNITS; do ST[$p,$u]=MISSING; done; done
  if [ -n "${FAKE_ST:-}" ]; then for p in $PLACES; do for u in $UNITS; do ST[$p,$u]=$($FAKE_ST $p ${JOB[$p]} $u); done; done; return; fi
  local rj=""; for p in $PLACES; do remote_place $p && rj="$rj,${JOB[$p]}"; done
  local rout=""; [ -n "$rj" ] && { rout=$(rem "sacct -X -n -P -j ${rj#,} -o JobID,State; echo END"); echo "$rout" | grep -q '^END' || rout=SSHFAIL; }
  for p in $PLACES; do
    local src; if remote_place $p; then [ "$rout" = SSHFAIL ] && { for u in $UNITS; do ST[$p,$u]=SSHFAIL; done; continue; }; src="$rout"; else src=$(sacct -X -n -P -j ${JOB[$p]} -o JobID,State 2>/dev/null); fi
    while IFS='|' read -r id s; do s=${s%% *}; case "$id" in
      ${JOB[$p]}_\[*) r=${id#*_[}; r=${r%]}; r=${r%%%*}; for part in ${r//,/ }; do a=${part%-*}; b=${part#*-}; for u in $(seq $a $b); do ST[$p,$u]=$s; done; done;;
      ${JOB[$p]}_*) u=${id#*_}; [[ "$u" =~ ^[0-9]+$ ]] && ST[$p,$u]=$s;;
    esac; done <<< "$src"
  done
}
sync_remote() { [ -n "${FAKE_REM:-}" ] && return 0; local ok=0; for p in $PLACES; do remote_place $p || continue; mkdir -p $R/copies/$p
  timeout 600 rsync -a -e "$EOPT" --exclude walkers.npy --exclude 'eval_*.npz' --exclude pool.npz --exclude 'jaxcache*' paderborn:$PR/copies/$p/ $R/copies/$p/ 2>/dev/null || ok=1; done; return $ok; }
done_ok() { tail -1 $R/copies/$1/unit_$2/unit_done.txt 2>/dev/null | grep -q "UNIT_DONE unit=$2 rc=0 "; }
nprog() { cat $R/copies/$1/unit_$2/*/progress.txt $R/copies/$1/unit_$2/B_*.log 2>/dev/null | grep -c PROGRESS; }
winner() { awk -v u=$1 '$1==u {print $2; exit}' $R/winners.txt; }
isdead() { grep -q "^$1 $2 " $R/dead.txt; }
ended() { case "$1" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED) return 0;; *) return 1;; esac; }
cancel() { [ -n "${NOCANCEL:-}" ] && { say "NOCANCEL $1 unit $2"; return 0; }; if remote_place $1; then rem "scancel ${JOB[$1]}_$2" >/dev/null; else scancel ${JOB[$1]}_$2; fi; say "scancel $1 ${JOB[$1]}_$2"; }
poll=0
while true; do
  poll=$((poll + 1)); fetch_states; sync_remote || say "Paderborn sync failed"
  undecided=0; line=""
  for u in $UNITS; do
    w=$(winner $u); [ -n "$w" ] && { line="$line u$u=$w"; for p in $PLACES; do [ $p != $w ] && ! isdead $p $u && ! ended "${ST[$p,$u]}" && [ "${ST[$p,$u]}" != MISSING ] && [ "${ST[$p,$u]}" != SSHFAIL ] && cancel $p $u; done; continue; }
    alive=0
    for p in $PLACES; do
      s=${ST[$p,$u]}; isdead $p $u && continue
      if [ "$s" = COMPLETED ] && done_ok $p $u; then echo "$u $p ${JOB[$p]}_$u $(date -Is)" >> $R/winners.txt; say "unit $u winner $p"; w=$p; break; fi
      if [ "$s" = SSHFAIL ]; then alive=1; continue; fi
      if ended "$s"; then echo "$p $u $s $(date -Is)" >> $R/dead.txt; say "copy $p unit $u ended $s (no win)"; continue; fi
      if [ "$s" = MISSING ]; then MISS[$p,$u]=$(( ${MISS[$p,$u]:-0} + 1 )); [ ${MISS[$p,$u]} -ge 10 ] && { echo "$p $u DISAPPEARED $(date -Is)" >> $R/dead.txt; say "copy $p unit $u disappeared"; continue; }; alive=1; continue; fi
      MISS[$p,$u]=0; alive=1
      if [ "$s" = RUNNING ]; then n=$(nprog $p $u); now=$(date +%s)
        if [ "${LASTN[$p,$u]:-x}" != "$n" ]; then LASTN[$p,$u]=$n; LASTT[$p,$u]=$now
        elif [ $(( now - ${LASTT[$p,$u]} )) -gt $STALL_S ]; then cancel $p $u; echo "$p $u STALLED $(date -Is)" >> $R/dead.txt; say "copy $p unit $u STALLED (no PROGRESS for ${STALL_S}s), cancelled"; fi; fi
    done
    [ -n "$w" ] && { line="$line u$u=$w"; for p in $PLACES; do [ $p != $w ] && ! ended "${ST[$p,$u]}" && [ "${ST[$p,$u]}" != MISSING ] && cancel $p $u; done; continue; }
    alive=0; for p in $PLACES; do isdead $p $u || alive=1; done
    [ $alive = 1 ] && { undecided=$((undecided + 1)); line="$line u$u:$(for p in $PLACES; do echo -n "${p:0:4}=${ST[$p,$u]:0:4}/$(nprog $p $u),"; done)"; } || line="$line u$u=DEAD"
  done
  say "poll $poll undecided $undecided |$line"
  [ $undecided = 0 ] && break
  [ $poll -ge $MAXPOLL ] && { say "MAXPOLL reached"; break; }
  sleep $POLL
done
# ---------------- final: sync winners in full, assemble
nwin=0; fin=COMPLETED; FAILU=""; mkdir -p $R/grade/P0 $R/grade/X1; : > $R/grade/grade_done.txt
for u in $UNITS; do
  w=$(winner $u)
  if [ -z "$w" ]; then FAILU="$FAILU $u"; continue; fi
  nwin=$((nwin + 1)); S=$R/copies/$w/unit_$u
  if remote_place $w && [ -z "${FAKE_REM:-}" ]; then for i in 1 2 3 4 5 6 7 8 9 10; do timeout 900 rsync -a -e "$EOPT" --exclude 'jaxcache*' paderborn:$PR/copies/$w/unit_$u/ $S/ && break; sleep 120; done; fi
  if [ $u = 0 ]; then for j in 0 1 2 3 4 5 6 7; do rm -rf $R/grade/P0/P0_$j; cp -a $S/P0_$j $R/grade/P0/P0_$j; done; rm -rf $R/signB; cp -a $S/B $R/signB; cp -a $S/B_*.log $S/B_cost.txt $R/signB/ 2>/dev/null
  else j=$((u - 1)); rm -rf $R/grade/X1/X1_$j; cp -a $S/X1_$j $R/grade/X1/X1_$j; fi
  cat $S/grade_done.txt >> $R/grade/grade_done.txt
done
if [ -n "$FAILU" ]; then fin=FAILED; how=$(for u in $FAILU; do awk -v u=$u '$2==u {print $3}' $R/dead.txt; done | sort -u | tr '\n' ' ')
  case "$how" in "STALLED ") fin=STALLED;; "DISAPPEARED ") fin=DISAPPEARED;; esac; say "failed units:$FAILU (copies ended: $how)"; fi
echo "$fin winners=$nwin/9 $(awk '{printf "u%s=%s ", $1, $2}' $R/winners.txt)" > $R/watcher_verdict.txt; say "final $fin ($nwin/9 units won)"
[ -n "${NOFINISH:-}" ] && { echo "BRANCH $fin"; exit 0; }
$T/job_finish.sh --run $R --job ${JOB[cip]} --state $fin --delta $DELTA --wake none >> $LOG 2>&1
