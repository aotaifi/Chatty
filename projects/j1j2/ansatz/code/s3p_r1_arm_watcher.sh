#!/bin/bash
# usage: arm_watcher.sh J1 J2   (the two placements of the same fit job; durable setsid watcher; last step job_finish.sh --wake none for the job that took the lock)
J1=$1; J2=$2; R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor; D=$R/fit_r1; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
export DONE_KEY='S3P_R1_FIT_DONE rc=0' DONE_FILE=$D/fit_done.txt
export STATE_CMD="bash $C/s3p_r1_state_pair.sh $D $J1 $J2"
export HB_CMD="find $D/out/progress.txt $D/inputs/inputs.log -type f -printf '%T@\\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1"
cat > $D/fin_wrap.sh <<'EOF'
#!/bin/bash
# job_finish.sh with the job id replaced by the one that took the lock
a=("$@"); ch=$(cat /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/fit_r1/chosen_job 2>/dev/null)
if [ -n "$ch" ]; then for i in "${!a[@]}"; do [ "${a[$i]}" = "--job" ] && a[$((i+1))]=$ch; done; fi
exec ${FIN_REAL:-/project/theorie/a/A.Otaifi/tools/job_finish.sh} "${a[@]}"
EOF
export FIN=$D/fin_wrap.sh
setsid nohup bash $C/watch_job.sh $D $J1 1800 120 /project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md > $D/watcher.out 2>&1 < /dev/null &
echo $! > $D/watcher_pid_launch.txt
