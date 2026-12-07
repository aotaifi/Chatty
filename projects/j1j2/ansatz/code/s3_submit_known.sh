#!/bin/bash
# POOR-START STORED LOOP: stage the s3 code on Paderborn, submit the known-case job (s3_known_pdb.sbatch, one H100, express QoS) and arm its durable watcher in the same action.
# usage: s3_submit_known.sh      (local run dir L must hold ANALYSIS_BRIEF.md; refuses if job_id.txt exists)
set -euo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; TAG=${TAG:-}; L=/scratch/a/A.Otaifi/j1j2_runs/r8x8_s3_known$TAG; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s3_known; R0=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r2
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; SSHO="ssh -o BatchMode=yes -o HostName=login4"; SYNCO="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"; QOS=${QOS:-express_hpcalot}
[ -f $L/ANALYSIS_BRIEF.md ] || { echo "no brief in $L"; exit 1; }; [ -e $L/job_id.txt ] && { echo "already submitted: $(cat $L/job_id.txt)"; exit 1; }
W=$(grep -m1 '^WALLTIME:' $L/ANALYSIS_BRIEF.md | awk '{print $2}')
python3 /project/theorie/a/A.Otaifi/tools/preflight.py $L $C/s3_known_pdb.sbatch > $L/PREFLIGHT.txt 2>&1 || { cat $L/PREFLIGHT.txt; echo "preflight failed"; exit 1; }
grep -q "^PREFLIGHT PASS" $L/PREFLIGHT.txt || { cat $L/PREFLIGHT.txt; exit 1; }
$SSHO paderborn "mkdir -p $R/code $R/inputs $R/run/out$TAG && cp -n $R0/code/*.py $R/code/ && cp -rn $R0/code/m1 $R/code/"
rsync -a -e "$SSHO" /scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz paderborn:$R/inputs/
rsync -a -e "$SSHO" $C/s3_lib.py $C/s3_known.py $C/s3_fit.py $C/s3_offpool.py $C/s3_grade.py $C/s3_targets.py paderborn:$R/code/
rsync -a -e "$SSHO" $C/s3_known_pdb.sbatch paderborn:$R/
( cd $C; sha256sum s3_lib.py s3_known.py s3_fit.py s3_offpool.py s3_grade.py s3_targets.py s3_known_pdb.sbatch ) > $L/code_sha256.txt
OUTL=$($SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; sbatch --parsable --no-requeue --qos=$QOS --time=$W --job-name=s3_known --export=ALL,RUNTAG=out$TAG,CASES=\"${CASES:-teacher a b r1 c d op g}\",EXTRA=\"${EXTRA:-}\" --output=$R/run/slurm-%j.out $R/s3_known_pdb.sbatch" 2>/dev/null)
ID=${OUTL%%;*}; [[ "$ID" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo $ID > $L/job_id.txt; echo "$(date '+%Y-%m-%d %H:%M') $ID paderborn r8x8_s3_known known cases qos $QOS time $W" >> $L/JOB_IDS.txt
STATE_CMD="bash $C/state_pdb.sh $ID" SYNC_CMD="rsync -a -e '$SYNCO' --exclude=jaxcache --exclude='*.npz' --exclude='lam_*' --exclude='walkers.npy' paderborn:$R/run/out$TAG/ $L/out/" DONE_FILE=$L/out/progress.txt DONE_KEY=S3_KNOWN_DONE POST_CMD="grep -h -E 'CASE|S3_KNOWN_DONE' $L/out/progress.txt > $L/ANALYSIS_KNOWN.md" \
setsid nohup bash $C/watch_job.sh $L $ID 900 60 $DELTA > $L/watcher.out 2>&1 < /dev/null &
sleep 3; WP=$(cat $L/watcher_pid.txt); echo "job $ID watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"
