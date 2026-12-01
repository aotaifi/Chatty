#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
# 8x8 stage-1 arm on the two-swap code, ONE chain per H100, 4-task array per arm (task k = chain ARM_k).  usage: sbatch --array=0-3 --qos=express_hpcalot --time=02:00:00 --job-name=ts_ARM --output=$R/run/ARM/slurm-%A_%a.out grade_ts_pdb.sbatch ARM
# Code snapshot $R/code (stage_ts / ts_stage.sh), walker = run_stop.py -> grade_hl.py|grade_pp.py with --ratios twoswap --audit 2 --audit_tol 1e-11 (f64) and the in-run stop (FNStop bar 1e-5 per site, floor 65, every 5, confirm 2).
set -uo pipefail
ARM=$1; K=${SLURM_ARRAY_TASK_ID:?array task}; NAME=${ARM}_$K; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s1/ts; RUN=$R/run/$ARM; OUT=$RUN/out; mkdir -p $OUT/$NAME.d
read -r name mode noise net start seed blocks burn maxsec M < <(grep -E "^$NAME " $R/chains_$ARM.txt)
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$R/inputs/params_final.npz G8_CONSTS=$R/inputs/consts.json GB_THETA=$R/inputs/theta_tail.npy
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo job=$SLURM_JOB_ID task=$K; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py m1/*.py); sha256sum $R/inputs/params_final.npz $R/inputs/consts.json $R/inputs/X0_${start}.npy $R/chains_$ARM.txt; } > $OUT/$NAME.d/run_metadata.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/$NAME.d/gpu_util.csv &
SM=$!
cd $R/code; PY=$R/../../venv_jax_0.8.2/bin/python; I=$R/inputs
GROUP=$OUT/${ARM}_0,$OUT/${ARM}_1,$OUT/${ARM}_2,$OUT/${ARM}_3
STOP="--stop_group $GROUP --stop_bar 1e-5 --stop_floor 65 --stop_every 5 --stop_confirm 2"
COMMON="--M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $I/X0_${start}.npy"
if [ "$ARM" = B1 ]; then
  $PY run_stop.py pp $OUT/$name --theta $I/theta_tail.npy --theta_sha cbeecc75 $COMMON $STOP --pad_rows 32 > $OUT/$name.d/$name.log 2>&1
else
  TH=""; [ "$mode" = S1 ] && TH="--theta $I/theta_last.npy"
  $PY run_stop.py hl $OUT/$name --net $net --mode $mode --noise $noise $TH $COMMON --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 --precision f64 $STOP > $OUT/$name.d/$name.log 2>&1
fi
rc=$?; kill $SM 2>/dev/null
echo "HL_DONE name=$name rc=$rc $(date -Is) $(grep -h 'STOP_REASON' $OUT/$name/progress.txt | tail -1 | grep -o 'STOP_REASON: [a-z ]*' | head -1)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$name.d/run_metadata.txt 2>/dev/null
exit $rc
