#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --no-requeue
# 8x8 EJ round arms EJ4, EJ13 (grade_hl.py --mode EJ4|EJ13) and B1 (grade_pp.py --theta theta_tail.npy, bare, sgn(M1)): 4 concurrent chains on ONE H100, copy of grade_s1_s1.sbatch with the code dir code_ej ($B/code and $B/code_s1 are NOT touched).
# usage: sbatch [--qos ... --time ... --job-name ... --output ...] grade_s1_ej.sbatch ARM   (chain table $B/chains_ARM.txt: lines "name mode noise net startname seed blocks burn maxsec M")
set -uo pipefail
ARM=$1; B=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1; RUN=$B/run_$ARM; O=$RUN/out; mkdir -p $O
CODE=$B/code_ej; export GFMC_M1_CODE=$B/code/m1 G8_PROD8=$B/inputs/params_final.npz G8_CONSTS=$B/inputs/consts.json GB_THETA=$B/inputs/theta_tail.npy
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.24 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=$B/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo job_id=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $CODE; sha256sum *.py); (cd $B/code; sha256sum m1/*.py); sha256sum $B/inputs/params_final.npz $B/inputs/consts.json $B/inputs/theta_tail.npy $B/inputs/X0_${ARM}_*.npy; } > $RUN/run_metadata.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $RUN/gpu_util.csv &
SM=$!
cd $CODE; PY=$B/../venv_jax_0.8.2/bin/python; I=$B/inputs; pids=()
while read -r name mode noise net start seed blocks burn maxsec M; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if [ "$ARM" = B1 ]; then
    $PY grade_pp.py $O/$name --theta $I/theta_tail.npy --theta_sha cbeecc75 --M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $I/X0_${start}.npy > $O/$name.log 2>&1 &
  else
    $PY grade_hl.py $O/$name --net $net --mode $mode --noise $noise --M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $I/X0_${start}.npy > $O/$name.log 2>&1 &
  fi
  pids+=($!)
done < $B/chains_$ARM.txt
bad=0; for p in "${pids[@]}"; do wait $p || bad=$((bad+1)); done
kill $SM 2>/dev/null
n=$(grep -l GFMC_AUG8_DONE $O/*/progress.txt | wc -l)
echo "HL_DONE tag=$ARM procs_ok=$n of ${#pids[@]} bad=$bad $(date -Is)" >> $O/grade_done.txt
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P >> $RUN/run_metadata.txt 2>/dev/null
exit $bad
