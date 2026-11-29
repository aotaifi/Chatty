#!/bin/bash
# K=3 round-6 chain gate (durable, setsid; = r6_chain.sh reduced to ONE arm k3 on the theorie copy fit_th + tab_th, no Paderborn copy, no race).  Slurm dependencies do not cross to the readout
# partition by themselves, so this script waits until BOTH watcher verdicts (k3/fit_th, k3/tab_th) are COMPLETED, checks the files, writes readout/arms.txt ('k3:th'), submits r6k3_readout.sbatch and arms
# r3_cpu_watch.sh on it (job_finish.sh --wake none: the VERDICT line of the READOUT job is the one the owner waits for; its id is in readout/job_id.txt).
# A failed fit/table: NOTHING is cancelled here (cancels need the PI); a line goes to readout/chain_verdict.txt and delta_today.md, no readout is submitted.  Gives up after GIVEUP s (default 4 d).
Q=${R1_CHAIN_Q:-/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r6k3}; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
DELTA=${R1_DELTA:-/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md}
POLL=${POLL:-120}; GIVEUP=${GIVEUP:-345600}; SB=${R1_SBATCH:-sbatch}; CW=${R1_CPUWATCH:-$C/r3_cpu_watch.sh}; t0=$(date +%s)
v() { head -c 9 "$1" 2>/dev/null | awk '{print $1}'; }
say() { echo "$(date -Is) $*" | tee -a $Q/readout/chain_verdict.txt; }
FD=$Q/k3/fit_th; TD=$Q/k3/tab_th
while true; do
  f=$(v $FD/watcher_verdict.txt); t=$(v $TD/watcher_verdict.txt)
  [ -n "$f" ] && [ "$f" != COMPLETED ] && { say "NOT SUBMITTED: fit verdict $f"; echo "$(date '+%Y-%m-%d %H:%M') VERDICT job K3-chain: fit $f, no readout submitted (nothing cancelled; dependent table job left for the lead) [$Q/readout/chain_verdict.txt]" >> $DELTA; exit 1; }
  [ -n "$t" ] && [ "$t" != COMPLETED ] && { say "NOT SUBMITTED: table verdict $t"; echo "$(date '+%Y-%m-%d %H:%M') VERDICT job K3-chain: table $t, no readout submitted [$Q/readout/chain_verdict.txt]" >> $DELTA; exit 1; }
  [ "$f" = COMPLETED ] && [ "$t" = COMPLETED ] && break
  [ $(( $(date +%s) - t0 )) -gt $GIVEUP ] && { say "GIVEUP: verdicts fit=$f tab=$t"; echo "$(date '+%Y-%m-%d %H:%M') VERDICT job K3-chain: GIVEUP fit=$f tab=$t [$Q/readout/chain_verdict.txt]" >> $DELTA; exit 1; }
  sleep $POLL
done
miss=""
[ -s $TD/tab_t6/round_1/la_table.npy ] || miss="$miss tab_t6"; [ -s $TD/theta_6.npy ] || miss="$miss theta_6"; [ -s $TD/theta_shas.json ] || miss="$miss theta_shas"
for N in 600 750 900 1050 1200 1350; do [ -s $FD/round_1/theta_step$N.npy ] || miss="$miss theta_step$N"; done; [ -s $FD/round_1/theta.npy ] || miss="$miss theta_final"
[ -n "$miss" ] && { say "NOT SUBMITTED: missing locally:$miss"; echo "$(date '+%Y-%m-%d %H:%M') VERDICT job K3-chain: readout not submitted, missing:$miss [$Q/readout/chain_verdict.txt]" >> $DELTA; exit 1; }
echo "k3:th" > $Q/readout/arms.txt
OUTL=$($SB --parsable --no-requeue --output=$Q/readout/slurm-%j.out $C/r6k3_readout.sbatch); JOB=${OUTL%%;*}
[[ "$JOB" =~ ^[0-9]+$ ]] || { say "sbatch failed: $OUTL"; exit 1; }
echo "$JOB" > $Q/readout/job_id.txt; echo "k3_readout $JOB $(date -Is)" >> $Q/job_ids.txt
setsid nohup $CW "$JOB" $Q/readout > $Q/readout/watcher.log 2>&1 < /dev/null &
echo $! > $Q/readout/watcher_pid.txt
say "SUBMITTED readout job $JOB; r3_cpu_watch pid $(cat $Q/readout/watcher_pid.txt) ppid=$(ps -o ppid= -p $(cat $Q/readout/watcher_pid.txt))"
