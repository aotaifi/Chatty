#!/bin/bash
# ROUND-2 GATE FROM M1: submit ONE job group and arm its durable watcher in the same action.  usage: s2_submit.sh {probe|consts|targets|fit|PSI1|PSI2}   [QOS env: express_hpcalot (default) | normal]
# Order: probe (timing, optional) ; consts and targets are independent ; fit needs consts PASS and targets PASS ; PSI1 needs nothing (theta_PSI1 = stage-1 theta, md5 fc373d91) ; PSI2 needs the fit (inputs/theta_PSI2.npy, put there by the fit watcher).
# All jobs on Paderborn H100 (express_hpcalot est. start now; normal QoS est. 12-06 00:41; theorie A40 est. 12-04 21:30, H100nvl 12-18: sbatch --test-only 2026-12-03 17:40).  Each watcher keys on the run's own verdict line, syncs the remote run dir,
# runs the brief's GATE lines through job_finish.sh and leaves VERDICT in delta_today.md.  The launcher is read by the lead before any submission; the staging worker submitted only 'probe'.
set -euo pipefail
JOB=${1:?probe|consts|targets|fit|PSI1|PSI2}
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; L=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r2
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; SSHO="ssh -o BatchMode=yes -o HostName=login4"; QOS=${QOS:-express_hpcalot}; SYNCO="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
LOC=$L/$JOB; [ -f $LOC/ANALYSIS_BRIEF.md ] || { echo "no brief in $LOC"; exit 1; }; [ -e $LOC/job_id.txt ] && { echo "already submitted: $(cat $LOC/job_id.txt)"; exit 1; }
W=$(grep -m1 '^WALLTIME:' $LOC/ANALYSIS_BRIEF.md | awk '{print $2}')
wake() { echo "owner wake: R='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} VERDICT job $1:'; until grep -qE \"\$R\" $DELTA; do sleep 120; done; grep -E \"\$R\" $DELTA"; }
case $JOB in
probe|probe2|probe3|probe4|probe5|recheck|consts|targets|fit) LAU=s2_job_${JOB}_pdb.sbatch; ARR=""; NAMEJ=s2_$JOB; RUNR=$R/run/$JOB; STATE=state_pdb.sh; EXP="ALL,JOB=$JOB"
  case $JOB in probe|probe2|probe3|probe4|probe5) DK=$LOC/out/progress.txt; KEY=PROBE_DONE; POST="true";;
    consts) DK=$LOC/out/progress.txt; KEY=CONSTS_DONE; POST="python3 $C/s2_gates.py consts $LOC/out | tee $LOC/ANALYSIS_CONSTS.md; grep -q 'S2_CONSTS_GATE PASS' $LOC/ANALYSIS_CONSTS.md && cp $LOC/out/consts.json $L/inputs/consts_psi1.json";;
    recheck) DK=$LOC/out/progress.txt; KEY=RECHECK_DONE; POST="mkdir -p $L/targets; python3 $C/s2_gates.py recheck $LOC/out | tee $L/targets/ANALYSIS_TARGETS.md";;
    targets) DK=$LOC/out/progress.txt; KEY=TARGETS_DONE; POST="python3 $C/s2_gates.py targets $LOC/out | tee $LOC/ANALYSIS_TARGETS.md";;
    fit) DK=$LOC/out/progress.txt; KEY=FIT_DONE; POST="python3 $C/s2_gates.py fit $LOC/out | tee $LOC/ANALYSIS_FIT.md; grep -q 'S2_FIT_GATE PASS' $LOC/ANALYSIS_FIT.md && cp $LOC/out/theta_last.npy $L/inputs/theta_PSI2.npy && rsync -a -e '$SSHO' $L/inputs/theta_PSI2.npy paderborn:$R/inputs/theta_PSI2.npy";;
  esac
  case $JOB in fit) [ -f $L/inputs/consts_psi1.json ] && grep -q "S2_TARGETS_GATE PASS" $L/targets/ANALYSIS_TARGETS.md || { echo "fit needs inputs/consts_psi1.json and a PASSed targets gate"; exit 1; }
       rsync -a -e "$SSHO" $L/inputs/consts_psi1.json paderborn:$R/inputs/consts_psi1.json; sed "s#CONSTS2#$R/inputs/consts_psi1.json#" $L/fit/spec.json.in > $L/fit/spec.json; rsync -a -e "$SSHO" $L/fit/spec.json paderborn:$R/fit_spec.json;; esac;;
PSI1|PSI2) LAU=s2_grade_pdb.sbatch; ARR="--array=0-7"; NAMEJ=s2_$JOB; RUNR=$R/run/$JOB; STATE=state_pdb_array.sh; DK=$LOC/out/grade_done.txt; KEY=HL_DONE; EXP="ALL,ARM=$JOB"
  [ $JOB = PSI2 ] && { [ -f $L/inputs/theta_PSI2.npy ] || { echo "PSI2 needs inputs/theta_PSI2.npy (fit PASS)"; exit 1; }; rsync -a -e "$SSHO" $L/inputs/theta_PSI2.npy paderborn:$R/inputs/theta_PSI2.npy; }
  POST="python3 $C/s2_analyze.py $L | tee $L/ANALYSIS_R2.md";;
*) echo "unknown job $JOB"; exit 1;;
esac
python3 /project/theorie/a/A.Otaifi/tools/preflight.py $LOC $L/launch/$LAU > $LOC/PREFLIGHT.txt 2>&1 || { cat $LOC/PREFLIGHT.txt; echo "preflight failed"; exit 1; }
grep -q "^PREFLIGHT PASS" $LOC/PREFLIGHT.txt || { cat $LOC/PREFLIGHT.txt; exit 1; }
OUTL=$($SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; mkdir -p $RUNR; sbatch --parsable --no-requeue $ARR --qos=$QOS --time=$W --job-name=$NAMEJ --output=$RUNR/slurm-%j.out --export=$EXP $R/$LAU" 2>/dev/null)
ID=${OUTL%%;*}; [[ "$ID" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
echo $ID > $LOC/job_id.txt; echo "$(date '+%Y-%m-%d %H:%M') $ID paderborn r8x8_exp1_r2 $JOB qos $QOS time $W $ARR" >> $LOC/JOB_IDS.txt
if [ -n "$ARR" ]; then SC="bash $C/state_pdb_array.sh $ID"; else SC="bash $C/state_pdb.sh $ID"; fi
STATE_CMD="$SC" SYNC_CMD="rsync -a -e '$SYNCO' --exclude=jaxcache --exclude='X0.npy' --include=c2_all.npz --exclude='*.npz' paderborn:$RUNR/ $LOC/" DONE_FILE=$DK DONE_KEY=$KEY POST_CMD="$POST" \
setsid nohup bash $C/watch_job.sh $LOC $ID 1200 120 $DELTA > $LOC/watcher.out 2>&1 < /dev/null &
sleep 3; WP=$(cat $LOC/watcher_pid.txt); echo "job $ID watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"; wake $ID
