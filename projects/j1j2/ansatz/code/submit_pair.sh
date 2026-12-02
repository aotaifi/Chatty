#!/bin/bash
# usage: submit_pair.sh   (Paderborn express H100, ONE 8-task array: tasks 0-3 = K chains, 4-7 = F chains, one H100 each).  Submits and arms the durable watcher in the same action.  NOT RUN by the staging worker.
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; LOC=/scratch/a/A.Otaifi/j1j2_runs/r8x8_pair; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_pair
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; SSHO="ssh -o BatchMode=yes -o HostName=login4"; QOS=${QOS:-express_hpcalot}
[ -f $LOC/ANALYSIS_BRIEF.md ] || { echo no brief; exit 1; }; [ -e $LOC/job_id.txt ] && { echo already submitted; exit 1; }
python3 /project/theorie/a/A.Otaifi/tools/preflight.py $LOC $LOC/launch/grade_pair_pdb.sbatch > $LOC/PREFLIGHT.txt 2>&1 || { cat $LOC/PREFLIGHT.txt; echo "preflight failed"; exit 1; }
W=$(grep -m1 '^WALLTIME:' $LOC/ANALYSIS_BRIEF.md | awk '{print $2}')
OUTL=$($SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; mkdir -p $R/run/out; sbatch --parsable --no-requeue --array=0-7 --qos=$QOS --time=$W --job-name=pair_KF --output=$R/run/slurm-%A_%a.out $R/grade_pair_pdb.sbatch" 2>/dev/null)
JOB=${OUTL%%;*}; [[ "$JOB" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo $JOB > $LOC/job_id.txt; echo "$(date '+%Y-%m-%d %H:%M') $JOB paderborn r8x8_pair K+F qos $QOS time $W array 0-7" >> $LOC/JOB_IDS.txt
STATE_CMD="bash $C/state_pdb_array.sh $JOB" \
SYNC_CMD="rsync -a -e 'ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4' --exclude=jaxcache --exclude='X0.npy' paderborn:$R/run/ $LOC/" \
DONE_FILE=$LOC/out/grade_done.txt DONE_KEY=HL_DONE POST_CMD="python3 $C/pair_analyze.py $LOC | tee $LOC/ANALYSIS_PAIR.md" \
setsid nohup bash $C/watch_job.sh $LOC $JOB 1200 120 $DELTA > $LOC/watcher.out 2>&1 < /dev/null &
sleep 3; WP=$(cat $LOC/watcher_pid.txt); echo "job $JOB watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"
echo "owner wake: R='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} VERDICT job $JOB:'; until grep -qE \"\$R\" $DELTA; do sleep 120; done; grep -E \"\$R\" $DELTA"
