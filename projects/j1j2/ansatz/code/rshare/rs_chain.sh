#!/bin/bash
# rs_chain.sh STATE NPAIR NC NAB CMEM ABMEM [AFTER_JOBID] : submit the four jobs of one state (C array -> DIRS -> A/B array -> ANALYZE) through tools/submit.sh; prints the ids and arms the watcher on the ANALYZE job.
# env: RUN (run dir, default runs/j1j2/reachable_share/STATE), OUT (default /scratch/a/A.Otaifi/reachable_share/STATE), TLIM_C, TLIM_AB (HH:MM:SS), EXTRA, SAMPLE, BLOCKS, PART (small|cluster)
set -u
STATE=$1; NPAIR=$2; NC=$3; NAB=$4; CMEM=$5; ABMEM=$6; AFTER=${7:-}
T=/project/theorie/a/A.Otaifi; C=$T/Chatty/organize/projects/j1j2/ansatz/code/rshare; RUN=${RUN:-$T/runs/j1j2/reachable_share/$STATE}; OUT=${OUT:-/scratch/a/A.Otaifi/reachable_share/$STATE}
mkdir -p $RUN/slurm $OUT/sets $OUT/logs
WT=${WT:-12:00:00}
cat > $RUN/ANALYSIS_BRIEF.md <<B
# ANALYSIS_BRIEF reachable_share $STATE: cross-fitted reachable share R = g^T S^-1 g / sigma2 of state $STATE. $NPAIR independent (A,B,C) row sets (own seed/walkers), rows A,B = $NAB, C = $NC; T(lambda) = g_A^T (S_C + lambda)^-1 g_B / sigma2 on the pair scatter, with K2 permuted null, K3 planted stiff/soft ladder (R 0.05, 0.20), BROKEN A = B, plain inverse (n_C-P-1)/n_C, in-sample, blocks. Design docs/designs/2026-12-22_reachable_share.md. Chain: C array -> DIRS -> A/B array -> ANALYZE (dependencies afterok). Output $OUT (result.json, result.txt).
GATE: python3 $C/rs_gate.py $OUT
WALLTIME: $WT
STORAGE: ${STORGB:-3} GB, $((3*NPAIR+10)) files
RESUME: planned
NEXT: gate PASS -> owner reads result.txt and writes the table. FAIL -> owner checks the logs in $OUT/logs, resubmits missing sets (finished sets are skipped).
B
TC=$WT; TA=$WT; PART=${PART:-th-ws}; PARTZ=${PARTZ:-th-ws}
cd $T
EXP="MODE=%s,STATE=$STATE,OUT=$OUT,NPAIR=$NPAIR,NC=$NC,NAB=$NAB,EXTRA=${EXTRA:-},SAMPLE=${SAMPLE:-},BLOCKS=${BLOCKS:-}"
sub() { tools/submit.sh $RUN $C/rs_job.sbatch "$@" 2>&1 | tee -a $RUN/submit_log.txt | grep -E "submitted|FAIL|not submitted" ; awk '{print $3}' $RUN/JOB_IDS.txt | tail -1; }
DEP1=""; [ -n "$AFTER" ] && DEP1="--dependency=afterok:$AFTER --kill-on-invalid-dep=yes"
JC=$(sub --partition=$PART -c 1 --mem=$CMEM --time=$TC --array=0-$((NPAIR-1)) $DEP1 --job-name=rs_${STATE}_C --output=$RUN/slurm/%x-%A_%a.out --export=ALL,$(printf "$EXP" C) | tail -1)
JD=$(sub --partition=$PARTZ -c ${DCPU:-4} --mem=${DMEM:-12G} --time=$WT --dependency=afterok:$JC --kill-on-invalid-dep=yes --job-name=rs_${STATE}_D --output=$RUN/slurm/%x-%j.out --export=ALL,$(printf "$EXP" DIRS) | tail -1)
JA=$(sub --partition=$PART -c 1 --mem=$ABMEM --time=$TA --array=0-$((2*NPAIR-1)) --dependency=afterok:$JD --kill-on-invalid-dep=yes --job-name=rs_${STATE}_AB --output=$RUN/slurm/%x-%A_%a.out --export=ALL,$(printf "$EXP" AB) | tail -1)
JZ=$(sub --partition=$PARTZ -c ${ACPU:-6} --mem=${ANMEM:-12G} --time=$WT --dependency=afterok:$JA --kill-on-invalid-dep=yes --job-name=rs_${STATE}_Z --output=$RUN/slurm/%x-%j.out --export=ALL,$(printf "$EXP" ANALYZE) | tail -1)
echo "jobs C=$JC DIRS=$JD AB=$JA ANALYZE=$JZ" | tee -a $RUN/JOBCHAIN.txt
(setsid nohup bash $T/Chatty/organize/projects/j1j2/ansatz/code/k5/k5_watch.sh $RUN $JZ "$OUT/run_metadata.txt" ${STALL:-14400} > $RUN/watcher.out 2>&1 < /dev/null & echo $! > $RUN/watcher_pid.txt)
