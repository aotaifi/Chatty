#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=00:55:00
# EXPERIMENT 1 ROUND-1 GATE: 8x8 grades of the snapshot S = rb8_prod params_01000 on the two-swap f64 code, ONE chain per H100, one 4-task array per arm: tasks 0-3 = <ARM>_0..3.
# usage: ARM=P0|E1|C0|K sbatch --array=0-3 --qos=<qos> --time=<walltime> --job-name=exp1_$ARM --output=$R/run/$ARM/slurm-%A_%a.out --export=ALL,ARM=$ARM exp1_grade_<ARM>_pdb.sbatch   (per-arm copies with the arm's --time, made by exp1_stage.sh; submit through exp1_submit.sh ARM, never by hand)
# Modes: P0 = sgn(S)|S| ; E1 = sgn(S)|S||u_S| (alpha_S, E_S, w_S of consts_S.json) ; C0 = sgn(S)|S|exp(net(spins)) (--theta c0_theta.npy) ; K = Re[w S (1 + alpha_S (E_L - E_S))] (own sign).  Code snapshot $R/code (sha256 in run_metadata), walker run_stop.py hl.
# In-run stop: FNStop bar 5e-6 with floor = ceiling (blocks), so the rule can only stop at the ceiling: fixed length (as the K baseline run).
set -uo pipefail
ARM=${ARM:?ARM}; T=${SLURM_ARRAY_TASK_ID:?array task}; NAME=${ARM}_$T
R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r1; OUT=$R/run/$ARM/out; mkdir -p $OUT/$NAME.d
read -r name mode seed blocks burn maxsec M < <(grep -E "^$NAME " $R/chains_exp1.txt)
I=$R/inputs; CONSTS=$I/consts_w.json; EXTRA=""
case $ARM in
  K|E1) CONSTS=$I/consts_S.json; [ -f $CONSTS ] || { echo "no $CONSTS (the constants job has not delivered)" > $OUT/$NAME.d/FAILED.txt; exit 3; } ;;
  C0)   [ -f $I/c0_theta.npy ] || { echo "no $I/c0_theta.npy (the fit has not delivered)" > $OUT/$NAME.d/FAILED.txt; exit 3; }; EXTRA="--theta $I/c0_theta.npy" ;;
esac
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$I/params_S.npz G8_PROD8_SHA=0ae7ca5b1f72a69bbf7cacd91177a26adbd69f45f565359b71454c5c87f0c355 G8_CONSTS=$CONSTS GB_THETA=$I/theta_tail.npy
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo job=$SLURM_JOB_ID task=$T arm=$ARM mode=$mode; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py m1/*.py); sha256sum $I/params_S.npz $CONSTS $I/X0_${NAME}.npy $R/chains_exp1.txt; [ -n "$EXTRA" ] && sha256sum $I/c0_theta.npy; cat $CONSTS; } > $OUT/$NAME.d/run_metadata.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 5 > $OUT/$NAME.d/gpu_util.csv &
SM=$!
cd $R/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
GROUP=$OUT/${ARM}_0,$OUT/${ARM}_1,$OUT/${ARM}_2,$OUT/${ARM}_3
STOP="--stop_group $GROUP --stop_bar 5e-6 --stop_floor $blocks --stop_every 5 --stop_confirm 2"
COMMON="--M $M --dtau 0.1 --blocks $blocks --burn $burn --seed $seed --wchunk 256 --maxsec $maxsec --X0 $I/X0_${NAME}.npy"
$PY run_stop.py hl $OUT/$name --net B0 --mode $mode $EXTRA --noise 0 --delta 0 $COMMON --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 --precision f64 $STOP > $OUT/$name.d/$name.log 2>&1
rc=$?; kill $SM 2>/dev/null
echo "HL_DONE name=$name rc=$rc $(date -Is) $(grep -h 'STOP_REASON' $OUT/$name/progress.txt | tail -1 | grep -o 'STOP_REASON: [a-z ]*' | head -1)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME.d/run_metadata.txt 2>/dev/null
exit $rc
