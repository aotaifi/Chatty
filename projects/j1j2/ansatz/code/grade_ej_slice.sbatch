#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=38G
#SBATCH --no-requeue
# EJ round arms EJ4 / EJ13 (grade_hl.py --mode) and B1 (grade_pp.py --theta), ONE chain per job on a theorie slice (pattern of K_theorie/grade_k_slice.sbatch).
# usage: sbatch [--time ... --job-name ... --output ...] grade_ej_slice.sbatch ARM CHAINNAME   (row of $RUNS/ARM/chains_ARM.txt; output to $RUNS/ARM/out/CHAINNAME; 4 jobs per arm, one per chain)
set -uo pipefail
ARM=$1; NAME=$2; RUNS=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1; B=$RUNS/EJ_theorie; TAB=$RUNS/$ARM/chains_$ARM.txt; OUT=$RUNS/$ARM/out
read -r name mode noise net start seed blocks burn maxsec M < <(grep -E "^$NAME " $TAB)
maxsec=${MAXSEC:-21600}   # theorie: the chain-table maxsec is the Paderborn H100 cap
O=$OUT/$name; mkdir -p $OUT/$name.d
export GFMC_M1_CODE=$B/code/m1 G8_PROD8=$B/inputs/params_final.npz G8_CONSTS=$B/inputs/consts.json GB_THETA=$B/inputs/theta_tail.npy
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=$B/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo job_id=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $B/code; sha256sum *.py m1/*.py); sha256sum $B/inputs/*; } > $OUT/$name.d/run_metadata.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/$name.d/gpu_util.csv &
SM=$!
cd $B/code; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
if [ "$ARM" = B1 ]; then
  $PY grade_pp.py $O --theta $B/inputs/theta_tail.npy --theta_sha cbeecc75 --M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $B/inputs/X0_${start}.npy > $OUT/$name.d/$name.log 2>&1
else
  $PY grade_hl.py $O --net $net --mode $mode --noise $noise --M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $B/inputs/X0_${start}.npy > $OUT/$name.d/$name.log 2>&1
fi
rc=$?; kill $SM 2>/dev/null
echo "HL_DONE name=$name rc=$rc $(date -Is)" >> $OUT/$name.d/done.txt
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$name.d/run_metadata.txt 2>/dev/null
exit $rc
