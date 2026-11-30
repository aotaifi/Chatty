#!/bin/bash
# usage: submit_ej.sh ARM TIME [QOS]   (ARM in EJ4 EJ13 B1; stage_ej.sh ARM run first; RUNS/ARM/ANALYSIS_BRIEF.md and chains_ARM.txt exist).  Submits on Paderborn and arms the durable watcher in the same action (headline_p1/scripts/submit.sh pattern).
# NOT RUN by the worker that wrote it (brief: stage only).  Copy of submit_s1.sh with the EJ launcher; watch_job.sh ends in job_finish.sh --wake none.
set -euo pipefail
ARM=$1; TIME=$2; QOS=${3:-express_hpcalot}; case $ARM in EJ4|EJ13|B1|Eb13|Eb4) ;; *) echo "ARM must be EJ4, EJ13, B1, Eb13 or Eb4"; exit 1;; esac
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1; LOC=$RUNS/$ARM; LAUNCH=grade_s1_ej.sbatch
DELTA=/project/theorie/a/A.Otaifi/j1j2/repo/delta_today.md; SSHO="ssh -o BatchMode=yes -o HostName=login4"
[ -f $LOC/ANALYSIS_BRIEF.md ] || { echo no brief; exit 1; }; [ -e $LOC/job_id.txt ] && { echo already submitted; exit 1; }
W=$(grep -m1 '^WALLTIME:' $LOC/ANALYSIS_BRIEF.md | awk '{print $2}'); [ "$W" = "$TIME" ] || { echo "TIME $TIME != brief WALLTIME $W"; exit 1; }
OUTL=$($SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; mkdir -p $R/run_$ARM; sbatch --parsable --no-requeue --qos=$QOS --time=$TIME --job-name=r8s1_$ARM --output=$R/run_$ARM/slurm-%j.out $R/$LAUNCH $ARM" 2>/dev/null)
JOB=${OUTL%%;*}; [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo $JOB > $LOC/job_id.txt; echo "$(date '+%Y-%m-%d %H:%M') $JOB paderborn r8x8_stage1 $ARM qos $QOS time $TIME" >> $RUNS/JOB_IDS.txt
STATE_CMD="bash $C/state_pdb.sh $JOB" \
SYNC_CMD="rsync -a -e 'ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4' --exclude=jaxcache --exclude='X0.npy' paderborn:$R/run_$ARM/ $LOC/" \
DONE_FILE=$LOC/out/grade_done.txt DONE_KEY=HL_DONE \
POST_CMD="python3 $C/s1_analyze.py $ARM $LOC | tee $LOC/ANALYSIS.md" \
setsid nohup bash $C/watch_job.sh $LOC $JOB 1200 120 $DELTA > $LOC/watcher.out 2>&1 < /dev/null &
sleep 3; WP=$(cat $LOC/watcher_pid.txt); echo "job $JOB watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"
echo "owner wake: R='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} VERDICT job $JOB:'; until grep -qE \"\$R\" $DELTA; do sleep 120; done; grep -E \"\$R\" $DELTA"
