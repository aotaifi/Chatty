#!/bin/bash
# EXPERIMENT 1 ROUND-1 GATE: submit ONE job group and arm its durable watcher in the same action.  usage: exp1_submit.sh {consts|targets|fit|P0|E1|C0|K}   [QOS env: express_hpcalot (default) | normal on Paderborn]
# NOT RUN by the staging worker.  Order: consts, targets, P0 can start at once (independent); E1 and K need inputs/consts_S.json (consts PASS); fit needs consts + targets PASS; C0 needs the fit (inputs/c0_theta.npy).
#   consts, P0, E1, C0, K: Paderborn H100 (consts: one task; arms: --array=0-3).  targets, fit: theorie A40 (cip,inter), through tools/submit.sh (preflight, JOB_IDS.txt).
# Each watcher keys on the run's own verdict line, syncs the remote run dir, runs the brief's GATE lines through job_finish.sh and leaves VERDICT in delta_today.md.
set -euo pipefail
JOB=${1:?consts|targets|fit|P0|E1|C0|K}
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; L=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r1
DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md; SSHO="ssh -o BatchMode=yes -o HostName=login4"; QOS=${QOS:-express_hpcalot}; SYNCO="ssh -o BatchMode=yes -o ConnectTimeout=30 -o HostName=login4"
LOC=$L/$JOB; [ -f $LOC/ANALYSIS_BRIEF.md ] || { echo "no brief in $LOC"; exit 1; }; [ -e $LOC/job_id.txt ] && { echo "already submitted: $(cat $LOC/job_id.txt)"; exit 1; }
W=$(grep -m1 '^WALLTIME:' $LOC/ANALYSIS_BRIEF.md | awk '{print $2}')
wake() { echo "owner wake: R='^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2} VERDICT job $1:'; until grep -qE \"\$R\" $DELTA; do sleep 120; done; grep -E \"\$R\" $DELTA"; }
case $JOB in
targets|fit)
  LAU=$L/launch/exp1_${JOB}_a40.sbatch
  [ $JOB = fit ] && { [ -f $L/inputs/consts_S.json ] && grep -q "EXP1_TARGETS_GATE PASS" $L/targets/gate_output.txt || { echo "fit needs inputs/consts_S.json and a PASSed targets gate"; exit 1; }; }
  OUTL=$(bash /project/theorie/a/A.Otaifi/tools/submit.sh $LOC $LAU --time=$W) || { echo "$OUTL"; exit 1; }; echo "$OUTL" | tail -3
  ID=$(echo "$OUTL" | grep -oE 'submitted [0-9]+' | awk '{print $2}'); [[ "$ID" =~ ^[0-9]+$ ]] || { echo "no job id parsed"; exit 1; }
  echo $ID > $LOC/job_id.txt
  if [ $JOB = targets ]; then DONE_FILE=$LOC/targets.log DONE_KEY="EXP1_TARGETS DONE" POST_CMD="python3 $C/exp1_gates.py targets $LOC" ; else DONE_FILE=$LOC/progress.txt DONE_KEY=FIT_DONE POST_CMD="[ -f $LOC/c0_theta.npy ] && cp $LOC/c0_theta.npy $L/inputs/c0_theta.npy; python3 $C/exp1_gates.py fit $LOC"; fi
  export DONE_FILE DONE_KEY POST_CMD
  setsid nohup bash $C/watch_job.sh $LOC $ID 1500 120 $DELTA > $LOC/watcher.out 2>&1 < /dev/null &
  sleep 3; WP=$(cat $LOC/watcher_pid.txt); echo "job $ID watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"; wake $ID;;
consts|P0|E1|C0|K)
  if [ $JOB = consts ]; then LAU=exp1_consts_pdb.sbatch; ARR=""; NAMEJ=exp1_consts; RUNR=$R/run/consts; STATE=state_pdb.sh; DK=$LOC/out/progress.txt; KEY=VMC_DONE
  else LAU=exp1_grade_${JOB}_pdb.sbatch; ARR="--array=0-3"; NAMEJ=exp1_$JOB; RUNR=$R/run/$JOB; STATE=state_pdb_array.sh; DK=$LOC/out/grade_done.txt; KEY=HL_DONE; fi
  case $JOB in E1|K) [ -f $L/inputs/consts_S.json ] || { echo "needs inputs/consts_S.json (constants job PASS)"; exit 1; }; rsync -a -e "$SSHO" $L/inputs/consts_S.json paderborn:$R/inputs/consts_S.json;;
               C0) [ -f $L/inputs/c0_theta.npy ] || { echo "needs inputs/c0_theta.npy (fit PASS)"; exit 1; }; rsync -a -e "$SSHO" $L/inputs/c0_theta.npy paderborn:$R/inputs/c0_theta.npy;; esac
  python3 /project/theorie/a/A.Otaifi/tools/preflight.py $LOC $L/launch/$LAU > $LOC/PREFLIGHT.txt 2>&1 || { cat $LOC/PREFLIGHT.txt; echo "preflight failed"; exit 1; }
  grep -q "^PREFLIGHT PASS" $LOC/PREFLIGHT.txt || { cat $LOC/PREFLIGHT.txt; exit 1; }
  OUTL=$($SSHO paderborn "export PATH=/opt/software/slurm/25.11.8-1/bin:\$PATH; mkdir -p $RUNR; sbatch --parsable --no-requeue $ARR --qos=$QOS --time=$W --job-name=$NAMEJ --output=$RUNR/slurm-%A_%a.out --export=ALL,ARM=$JOB $R/$LAU" 2>/dev/null)
  ID=${OUTL%%;*}; [[ "$ID" =~ ^[0-9]+$ ]] || { echo "sbatch failed: $OUTL"; exit 1; }
  echo $ID > $LOC/job_id.txt; echo "$(date '+%Y-%m-%d %H:%M') $ID paderborn r8x8_exp1_r1 $JOB qos $QOS time $W $ARR" >> $LOC/JOB_IDS.txt
  [ $JOB = consts ] && SC="bash $C/state_pdb.sh $ID" || SC="bash $C/state_pdb_array.sh $ID"
  if [ $JOB = consts ]; then POST="python3 $C/exp1_gates.py consts $LOC | tee $LOC/ANALYSIS_CONSTS.md; grep -q 'EXP1_CONSTS PASS' $LOC/ANALYSIS_CONSTS.md && cp $LOC/out/consts.json $L/inputs/consts_S.json"
  else POST="python3 $C/exp1_gates.py grade $LOC $JOB | tee $LOC/ANALYSIS_$JOB.md"; fi
  STATE_CMD="$SC" SYNC_CMD="rsync -a -e '$SYNCO' --exclude=jaxcache --exclude='X0.npy' paderborn:$RUNR/ $LOC/" DONE_FILE=$DK DONE_KEY=$KEY POST_CMD="$POST" \
  setsid nohup bash $C/watch_job.sh $LOC $ID 1200 120 $DELTA > $LOC/watcher.out 2>&1 < /dev/null &
  sleep 3; WP=$(cat $LOC/watcher_pid.txt); echo "job $ID watcher pid $WP ppid=$(ps -o ppid= -p $WP | tr -d ' ')"; wake $ID;;
*) echo "unknown job $JOB"; exit 1;;
esac
