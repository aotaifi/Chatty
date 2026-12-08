#!/bin/bash
# pp8_watch.sh RUN GPUJOB CPUJOB PDBJOB : (symmetric run: RUN = runs/j1j2/pp8_pure/sym, PR = Paderborn .../pp8_pure/sym, COMPLETED needs NSTOP = 2 STOP_REASON lines, one per BC arm) race + follow watcher for the pure-PP 8x8 training, three copies of one run:
#   gpu = theorie cip A40-16gb (RUN/train_gpu), cpu = theorie cluster 32 cores (RUN/train_cpu), pdb = Paderborn gpu_a40 (remote $PR/train_pdb, synced to RUN/train_pdb).
# Race: the first copy with a PROGRESS line in its train.log wins; the others are scancelled (Paderborn via ssh, retried each poll until the cancel is verified).
# On the win the rates job is submitted on the winner's placement with --dependency=afterok:<winner> (theorie: tools/submit.sh RUN/rates code/pp8_rates.sbatch;
# Paderborn: ssh sbatch pp8_rates_pdb.sbatch, id appended to RUN/rates/JOB_IDS.txt). Follow the winner: COMPLETED/FAILED/TIMEOUT/DISAPPEARED (10 empty polls),
# STALLED (no new PROGRESS line for STALL_S = 6000 s); COMPLETED needs STOP_REASON in train.log. Paderborn: ssh failures give SSHFAIL (never 'ended', never a stall:
# the stall clock runs only on successful syncs; 30 failed polls in a row are logged). Then RUN/WINNER.txt, RUN/watcher_verdict.txt, job_finish.sh --run RUN.
# If the training COMPLETED: follow the rates job the same way (Paderborn: sync $PR/rates back to RUN/rates), then job_finish.sh --run RUN/rates; otherwise cancel it.
# Test hooks: FAKE_SACCT (cmd JOB -> state, for all three), FAKE_REM=1 (no ssh/rsync: pdb log read from RUN/train_pdb), POLL, STALL_S, VERIFY_WAIT, NOFINISH=1, NOCANCEL=1, NOSUBMIT=1 (FAKE_RJ = rates job id to follow).
R=$1; G=$2; P=$3; D=$4; DELTA=${DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}; LOG=$R/watcher.log; POLL=${POLL:-120}; STALL_S=${STALL_S:-6000}
PR=${PR:-/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sym}; NSTOP=${NSTOP:-2}; SB=/opt/software/slurm/25.11.8-1/bin; T=/project/theorie/a/A.Otaifi/tools
EOPT="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
say() { echo "$(date -Is) $*" >> $LOG; }
rem() { timeout 120 $EOPT paderborn "export PATH=$SB:\$PATH; $1" 2>/dev/null; }
lst() { if [ -n "${FAKE_SACCT:-}" ]; then $FAKE_SACCT $1; else sacct -X -n -P -j $1 -o State 2>/dev/null | head -1 | sed 's/ .*//'; fi; }
rst() { if [ -n "${FAKE_SACCT:-}" ]; then $FAKE_SACCT $1; return; fi; o=$(rem "echo S=\$(sacct -X -n -P -j $1 -o State | head -1 | sed 's/ .*//'); echo END"); echo "$o" | grep -q '^END' && echo "$o" | sed -n 's/^S=//p' || echo SSHFAIL; }
sync_dir() { [ -n "${FAKE_REM:-}" ] && return 0; mkdir -p $R/$2; timeout 300 rsync -a -e "$EOPT" paderborn:$PR/$1/ $R/$2/ 2>/dev/null; }
sync_log() { [ -n "${FAKE_REM:-}" ] && return 0; mkdir -p $R/train_pdb; timeout 120 rsync -a -e "$EOPT" paderborn:$PR/train_pdb/train.log $R/train_pdb/ 2>/dev/null; }
st() { case $1 in pdb) rst $D;; gpu) lst $G;; cpu) lst $P;; esac; }
jid() { case $1 in pdb) echo $D;; gpu) echo $G;; cpu) echo $P;; esac; }
np_() { grep -c PROGRESS $R/train_$1/train.log 2>/dev/null || echo 0; }
ended() { case "$1" in COMPLETED|FAILED|TIMEOUT|CANCELLED*|NODE_FAIL|OUT_OF_MEMORY|BOOT_FAIL|DEADLINE|PREEMPTED) return 0;; *) return 1;; esac; }
cancel() { [ -n "${NOCANCEL:-}" ] && return 0; if [ $1 = pdb ]; then rem "scancel $D" >/dev/null; else scancel $(jid $1); fi; }
# ---------------- race
W=""; fsh=0
while [ -z "$W" ]; do
  sync_log && fsh=0 || fsh=$((fsh+1)); s_g=$(st gpu); s_c=$(st cpu); s_d=$(st pdb)
  n_g=$(np_ gpu); n_c=$(np_ cpu); n_d=$(np_ pdb); say "race gpu $G $s_g n=$n_g | cpu $P $s_c n=$n_c | pdb $D $s_d n=$n_d"
  [ $fsh -ge 30 ] && { say "Paderborn sync failed $fsh polls in a row"; fsh=0; }
  for c in gpu cpu pdb; do [ "$(np_ $c)" -gt 0 ] && { W=$c; break; }; done
  [ -z "$W" ] && ended "$s_g" && ended "$s_c" && ended "$s_d" && { W=none; break; }
  [ -z "$W" ] && sleep $POLL
done
if [ "$W" = none ]; then fin=FAILED; WJ=$G; say "all ended before any PROGRESS: gpu $s_g cpu $s_c pdb $s_d"; echo none > $R/WINNER.txt
else
  WJ=$(jid $W); echo "$R/train_$W job $WJ" > $R/WINNER.txt; say "winner $W ($WJ)"
  LOSERS=""; for c in gpu cpu pdb; do [ $c != $W ] && LOSERS="$LOSERS $c"; done
  for c in $LOSERS; do cancel $c; done
  # rates job on the winner's placement, held until the training ends OK
  RJ=""; mkdir -p $R/rates
  if [ -z "${NOSUBMIT:-}" ]; then
    case $W in
      gpu) RJ=$($T/submit.sh $R/rates $R/code/pp8_rates.sbatch --export=ALL,DEV=gpu,R=$R --dependency=afterok:$WJ -p cip --gres=gpu:a40-16gb:1 -c 4 --mem=24G --job-name=pp8_rates --output=$R/rates/slurm-%j.out 2>>$LOG | sed -n 's/^submitted //p');;
      cpu) RJ=$($T/submit.sh $R/rates $R/code/pp8_rates.sbatch --export=ALL,DEV=cpu,R=$R --dependency=afterok:$WJ -p cluster -c 32 --hint=nomultithread --constraint=x86-64-v3 --exclude=$(sinfo -p cluster -N -h -o '%N' | grep dell | sort -u | paste -sd,) --mem=24G --job-name=pp8_rates --output=$R/rates/slurm-%j.out 2>>$LOG | sed -n 's/^submitted //p');;
      pdb) for i in 1 2 3 4 5; do o=$(rem "cd $PR && mkdir -p $PR/rates && sbatch --parsable --export=ALL,P=$PR --dependency=afterok:$D --output=$PR/rates/slurm-%j.out code/pp8_rates_pdb.sbatch"); RJ=$(echo "$o" | tr -dc 0-9); [ -n "$RJ" ] && break; sleep 60; done
           [ -n "$RJ" ] && echo "$(date '+%Y-%m-%d %H:%M') $RJ paderborn pp8_pure rates gpu_a40 qos nhr_low_gpu_a40 time 06:00:00 dependency afterok:$D launcher code/pp8_rates_pdb.sbatch (submitted by pp8_watch.sh)" >> $R/rates/JOB_IDS.txt;;
    esac
    say "rates job submitted on $W: '${RJ}'"
  else RJ=${FAKE_RJ:-}
  fi
  # verify the losers are cancelled (Paderborn retried while ssh fails)
  for c in $LOSERS; do for i in $(seq 1 30); do v=$(st $c); case "$v" in CANCELLED*|COMPLETED|FAILED|TIMEOUT) break;; SSHFAIL|"") sleep ${VERIFY_WAIT:-60}; cancel $c;; *) sleep ${VERIFY_WAIT:-10}; cancel $c;; esac; done; say "loser $c ($(jid $c)) state '$v'"; done
  miss=0; prev=-1; last=$(date +%s); fsh=0
  while true; do
    [ $W = pdb ] && { sync_log && fsh=0 || fsh=$((fsh+1)); }
    s=$(st $W); n=$(np_ $W); say "follow $W $WJ $s n=$n"
    [ $fsh -ge 30 ] && { say "Paderborn sync failed $fsh polls in a row"; fsh=0; }
    if [ "$s" = SSHFAIL ]; then sleep $POLL; continue; fi
    if [ -z "$s" ]; then miss=$((miss+1)); [ $miss -ge 10 ] && { fin=DISAPPEARED; break; }; else miss=0; fi
    if ended "$s"; then case "$s" in COMPLETED) fin=COMPLETED;; TIMEOUT) fin=TIMEOUT;; *) fin=FAILED;; esac; break; fi
    if [ "$s" = RUNNING ]; then [ "$n" != "$prev" ] && { prev=$n; last=$(date +%s); }; [ $(( $(date +%s) - last )) -gt $STALL_S ] && { fin=STALLED; break; }; fi
    sleep $POLL
  done
  if [ $W = pdb ]; then for i in 1 2 3 4 5 6 7 8 9 10; do sync_dir train_pdb train_pdb && break; sleep 120; done; fi
  [ $fin = COMPLETED ] && [ "$(grep -c STOP_REASON $R/train_$W/train.log 2>/dev/null)" -lt $NSTOP ] && fin=FAILED
fi
echo "$fin winner=$W job=$WJ rates=${RJ:-none}" > $R/watcher_verdict.txt; say "final training $fin"
[ -n "${NOFINISH:-}" ] && echo "BRANCH $fin"
[ -z "${NOFINISH:-}" ] && $T/job_finish.sh --run $R --job $WJ --state $fin --delta $DELTA --wake none >> $LOG 2>&1
# ---------------- rates job
[ -z "${RJ:-}" ] && exit 0
if [ $fin != COMPLETED ]; then
  if [ $W = pdb ]; then rem "scancel $RJ" >/dev/null; else scancel $RJ; fi; say "training $fin: rates job $RJ cancelled"; exit 0
fi
miss=0; while true; do
  if [ $W = pdb ]; then s=$(rst $RJ); else s=$(lst $RJ); fi; say "rates $RJ $s"
  if [ "$s" = SSHFAIL ]; then sleep $POLL; continue; fi
  if [ -z "$s" ]; then miss=$((miss+1)); [ $miss -ge 10 ] && { rf=DISAPPEARED; break; }; else miss=0; fi
  if ended "$s"; then case "$s" in COMPLETED) rf=COMPLETED;; TIMEOUT) rf=TIMEOUT;; *) rf=FAILED;; esac; break; fi
  sleep $POLL
done
if [ $W = pdb ]; then for i in 1 2 3 4 5 6 7 8 9 10; do sync_dir rates rates && break; sleep 120; done; fi
[ $rf = COMPLETED ] && ! grep -q RATES_DONE $R/rates/rates.txt 2>/dev/null && rf=FAILED
echo "$rf job=$RJ placement=$W" > $R/rates/watcher_verdict.txt; say "final rates $rf"
[ -n "${NOFINISH:-}" ] && { echo "RATES $rf"; exit 0; }
$T/job_finish.sh --run $R/rates --job $RJ --state $rf --delta $DELTA --wake none >> $LOG 2>&1
