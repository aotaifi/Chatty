#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# ROUND-2 GATE FROM M1, non-grade jobs on one Paderborn H100: JOB=probe|probe2|recheck|probe3|probe4|probe5|consts|targets|fit.  usage (through s2_submit.sh JOB): sbatch --qos=<qos> --time=<walltime> --job-name=s2_$JOB --output=$R/run/$JOB/slurm-%j.out --export=ALL,JOB=$JOB s2_job_pdb.sbatch
#   probe   : s2_targets.py --probe 1000, s2_consts.py 64 samples (all bonds) and 256 samples (8 bonds): timing only.
#   consts  : alpha_2, E_2 of psi_1 (s2_consts.py; NS, KB set in $R/jobparams.sh).   targets : E_L[psi_1] on all 1,324,237 pool rows (s2_targets.py).   fit : net_2 (s2_fit.py, spec $R/fit_spec.json; needs run/consts/out/consts.json and run/targets/out).
set -uo pipefail
JOB=${JOB:?JOB}; R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r2; OUT=$R/run/$JOB/out; mkdir -p $OUT; source $R/jobparams.sh
export S2_STAGE1=$R/stage1 G8_PROD8=$R/inputs/params_final.npz G8_CONSTS=$R/inputs/consts.json GB_THETA=$R/inputs/theta_tail.npy GFMC_M1_CODE=$R/code/m1
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=8
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo job_id=$SLURM_JOB_ID job=$JOB; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py m1/*.py) | sha256sum; } > $OUT/run_metadata.txt
cd $R/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; TH=$R/inputs/theta_PSI1.npy; P=$R/stage1/pool_x_prod
case $JOB in
probe)
  $PY s2_targets.py $OUT/t --probe 1000 --theta1 $TH > $OUT/targets_probe.log 2>&1; echo "targets_probe_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_consts.py $OUT/c_all --ns 64 --kbonds 0 --xs 16 --theta1 $TH --pooldir $P > $OUT/consts_probe_all.log 2>&1; echo "consts_all_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_consts.py $OUT/c_k8 --ns 256 --kbonds 8 --xs 32 --theta1 $TH --pooldir $P > $OUT/consts_probe_k8.log 2>&1; echo "consts_k8_exit=$?" >> $OUT/run_metadata.txt
  echo "PROBE_DONE $(date -Is)" >> $OUT/progress.txt; rc=0;;
probe2)
  $PY s2_targets.py $OUT/t6 --probe 2048 --seed 6 --audit_tol 1e-5 --theta1 $TH > $OUT/targets_probe_tol1e-5.log 2>&1; echo "tp1_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_targets.py $OUT/t7 --probe 1024 --seed 6 --audit_tol 1e-11 --theta1 $TH > $OUT/targets_probe_tol1e-11.log 2>&1; echo "tp2_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_check8.py $OUT/check8.json > $OUT/check8.log 2>&1; echo "check8_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_consts.py $OUT/c_known --ns 8000 --kbonds 8 --xs 32 --audit_tol 1e-5 --theta1 $R/inputs/theta_zero.npy --pooldir $P > $OUT/consts_known.log 2>&1; echo "consts_known_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_consts_known.py $OUT/c_known $OUT/consts_known.json > $OUT/consts_known_check.log 2>&1; echo "consts_known_check_exit=$?" >> $OUT/run_metadata.txt
  echo "PROBE_DONE $(date -Is)" >> $OUT/progress.txt; rc=0;;
recheck)
  $PY s2_recheck.py $OUT/recheck.json --targets_out $R/run/targets/out --sub $R/inputs/sub450k.npz --log $R/run/targets/out/targets.log > $OUT/recheck.log 2>&1; rc=$?; mkdir -p $OUT; cp $OUT/recheck.json $OUT/recheck.json.bak 2>/dev/null; [ $rc = 0 ] && echo "RECHECK_DONE exit=$rc" >> $OUT/progress.txt;;
probe5)
  $PY s2_check8.py $OUT/check8.json > $OUT/check8.log 2>&1; echo "check8_exit=$?" >> $OUT/run_metadata.txt; echo "PROBE_DONE $(date -Is)" >> $OUT/progress.txt; rc=0;;
probe4)
  $PY s2_targets.py $OUT/ts --subsample $R/inputs/sub450k.npz --limit 2048 --audit_tol 1e-5 --theta1 $TH > $OUT/targets_sub_ok.log 2>&1; echo "sub_ok_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_targets.py $OUT/tf --subsample $R/inputs/sub450k.npz --limit 2048 --audit_tol 1e-5 --audit_fail 1e-9 --theta1 $TH > $OUT/targets_sub_broken.log 2>&1; echo "sub_broken_exit=$? (7 expected: the 2e-5 audit limit lowered to 1e-9 must stop the job)" >> $OUT/run_metadata.txt
  echo "PROBE_DONE $(date -Is)" >> $OUT/progress.txt; rc=0;;
probe3)
  $PY s2_consts.py $OUT/c_real --ns 6000 --kbonds 8 --xs 32 --audit_tol 1e-5 --ref $R/inputs/m1_vmc_pooled.json --theta1 $TH --pooldir $P > $OUT/consts_real.log 2>&1; echo "consts_real_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_consts_known.py $OUT/c_real $OUT/consts_known.json $R/inputs/m1_vmc_pooled.json > $OUT/consts_known_check.log 2>&1; echo "known_exit=$?" >> $OUT/run_metadata.txt
  $PY s2_check8.py $OUT/check8.json > $OUT/check8.log 2>&1; echo "check8_exit=$?" >> $OUT/run_metadata.txt
  echo "PROBE_DONE $(date -Is)" >> $OUT/progress.txt; rc=0;;
consts)  $PY s2_consts.py $OUT --ns $CONSTS_NS --kbonds $CONSTS_KB --xs 32 --audit_tol 1e-5 --ref $R/inputs/m1_vmc_pooled.json --theta1 $TH --pooldir $P > $OUT/stdout.txt 2>&1; rc=$?; [ $rc = 0 ] && echo "CONSTS_DONE exit=$rc" >> $OUT/progress.txt;;
targets) $PY s2_targets.py $OUT --audit_tol 5e-6 --subsample $R/inputs/sub450k.npz --theta1 $TH > $OUT/targets.log 2>&1; rc=$?; [ $rc = 0 ] && echo "TARGETS_DONE exit=$rc" >> $OUT/progress.txt;;
fit)     unset JAX_DEFAULT_MATMUL_PRECISION NVIDIA_TF32_OVERRIDE; $PY s2_fit.py $OUT $R/fit_spec.json > $OUT/fit.log 2>&1; rc=$?; [ $rc = 0 ] && echo "FIT_DONE exit=$rc" >> $OUT/progress.txt;;
esac
echo "exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt; sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
