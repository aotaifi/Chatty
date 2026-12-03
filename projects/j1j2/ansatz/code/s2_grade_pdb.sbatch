#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=01:10:00
# ROUND-2 GATE FROM M1: paired 8x8 grades of psi_1 (theta_1 = stage-1 S1 fit_lin_s1) and psi_2 (theta_2 = the round-2 fit), mode S1 of grade_hl.py (guide sgn(M1)|B_0| exp(r)), SAME code for both arms, two-swap f64.
# ONE chain per H100, one 8-task array per arm: task k of PSI1 and task k of PSI2 share the seed and X0_pair_k (chains_r2.txt).  Fixed length: stop floor = blocks = ceiling (the rule can only stop at the ceiling).
# usage (through s2_submit.sh ARM, never by hand): sbatch --array=0-7 --qos=<qos> --time=01:10:00 --job-name=s2_$ARM --output=$R/run/$ARM/slurm-%A_%a.out --export=ALL,ARM=$ARM s2_grade_pdb.sbatch
set -uo pipefail
ARM=${ARM:?ARM PSI1|PSI2}; T=${SLURM_ARRAY_TASK_ID:?array task}; NAME=${ARM}_$T
R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r2; OUT=$R/run/$ARM/out; mkdir -p $OUT/$NAME.d
read -r name mode seed blocks burn maxsec M pair < <(grep -E "^$NAME " $R/chains_r2.txt)
I=$R/inputs; TH=$I/theta_$ARM.npy
[ -f $TH ] || { echo "no $TH (the fit has not delivered)" > $OUT/$NAME.d/FAILED.txt; exit 3; }
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$I/params_final.npz G8_CONSTS=$I/consts.json GB_THETA=$I/theta_tail.npy
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo job=$SLURM_JOB_ID task=$T arm=$ARM mode=$mode seed=$seed pair=$pair; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py m1/*.py); sha256sum $I/params_final.npz $I/consts.json $TH $I/X0_pair_${pair}.npy $R/chains_r2.txt; md5sum $TH; } > $OUT/$NAME.d/run_metadata.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/$NAME.d/gpu_util.csv &
SM=$!
cd $R/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
GROUP=$(for k in 0 1 2 3 4 5 6 7; do printf "%s," $OUT/${ARM}_$k; done); GROUP=${GROUP%,}
STOP="--stop_group $GROUP --stop_bar 5e-6 --stop_floor $blocks --stop_every 5 --stop_confirm 2"
COMMON="--M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $I/X0_pair_${pair}.npy"
$PY run_stop.py hl $OUT/$name --net B0 --mode $mode --theta $TH --noise 0 --delta 0 $COMMON --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 --precision f64 $STOP > $OUT/$name.d/$name.log 2>&1
rc=$?; kill $SM 2>/dev/null
echo "HL_DONE name=$name rc=$rc $(date -Is) $(grep -h 'STOP_REASON' $OUT/$name/progress.txt | tail -1 | grep -o 'STOP_REASON: [a-z ]*' | head -1)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME.d/run_metadata.txt 2>/dev/null
exit $rc
