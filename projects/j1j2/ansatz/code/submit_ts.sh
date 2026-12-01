#!/bin/bash
# usage: submit_ts.sh ARM   (Paderborn express H100 job array, 4 tasks = 4 chains, one H100 each; arms E1 S1 EJ4 EJ13 B1 Eb13 Eb4).  Submits and arms the durable watcher in the same action.  NOT RUN by the staging worker.
set -euo pipefail
ARM=$1; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1/ts; LOC=$RUNS/$ARM
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; SSHO="ssh -o BatchMode=yes -o HostName=login4"; QOS=${QOS:-express_hpcalot}
[ -f $LOC/ANALYSIS_BRIEF.md ] || { echo no brief; exit 1; }; [ -e $LOC/job_id.txt ] && { echo already submitted; exit 1; }
W=$(grep -m1 '^WALLTIME:' $LOC/ANALYSIS_BRIEF.md | awk '{print $2}')
OUTL=$($SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; mkdir -p $R/run/$ARM/out; sbatch --parsable --no-requeue --array=0-3 --qos=$QOS --time=$W --job-name=ts_$ARM --output=$R/run/$ARM/slurm-%A_%a.out $R/grade_ts_pdb.sbatch $ARM" 2>/dev/null)
JOB=${OUTL%%;*}; [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo $JOB > $LOC/job_id.txt; echo "$(date '+%Y-%m-%d %H:%M') $JOB paderborn r8x8_stage1 ts $ARM qos $QOS time $W array 0-3" >> $RUNS/JOB_IDS.txt
STATE_CMD="bash $C/state_pdb_array.sh $JOB" \
SYNC_CMD="rsync -a -e 'ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4' --exclude=jaxcache --exclude='X0.npy' paderborn:$R/run/$ARM/ $LOC/" \
DONE_FILE=$LOC/out/grade_done.txt DONE_KEY=HL_DONE POST_CMD="python3 $C/s1_analyze.py $ARM $LOC | tee $LOC/ANALYSIS_S1.md" \
setsid nohup bash $C/watch_job.sh $LOC $JOB 1200 120 $DELTA > $LOC/watcher.out 2>&1 < /dev/null &
sleep 3; WP=$(cat $LOC/watcher_pid.txt); echo "job $JOB watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"
echo "owner wake: R='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} VERDICT job $JOB:'; until grep -qE \"\$R\" $DELTA; do sleep 120; done; grep -E \"\$R\" $DELTA"
