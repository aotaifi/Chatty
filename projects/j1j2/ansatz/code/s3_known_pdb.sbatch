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
# POOR-START STORED LOOP (amendment 5): known cases of the s3_* code on one H100 (s3_known.py cases teacher a b r1 c d op g, in this order; each case's line KNOWN_<case> PASS|FAIL).
# usage (through s3_submit_known.sh, never by hand): sbatch --qos=express_hpcalot --time=01:00:00 --output=$R/run/slurm-%j.out s3_known_pdb.sbatch
# Base of every case: rb8_prod final + M1 consts (the regression base; staged by r8x8_exp1_r2, read only).  Every stage logs wall time and GPU type (COST lines, run_metadata.txt).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_s3_known; R0=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_exp1_r2; OUT=$R/run/${RUNTAG:-out}; mkdir -p $OUT
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$R0/inputs/params_final.npz G8_CONSTS=$R0/inputs/consts.json GB_THETA=$R0/inputs/theta_tail.npy S1_PROD8=$R0/inputs/params_final.npz S1_CONSTS=$R0/inputs/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum s3_*.py grade_hl.py gfmc_b2.py s1_8x8_lib.py s2_lib.py pp2_lemma.py gfmc_aug8.py); } > $OUT/run_metadata.txt
cd $R/code
COM="--Xs $R0/inputs/X0_pair_0.npy,$R0/inputs/X0_pair_1.npy,$R0/inputs/X0_pair_2.npy,$R0/inputs/X0_pair_3.npy --params_wrong $R/inputs/params_00100.npz --X $R0/inputs/X0_pair_0.npy --X2 $R0/inputs/X0_pair_1.npy --pool $R0/stage1/targets --weights $R0/stage1/fit_lin_s1/weights.npz --steps 3000 --nfit 60000"
T0=$(date +%s); rcall=0
for c in ${CASES:-teacher a b r1 c d op g}; do
  t=$(date +%s); $PY s3_known.py $c $OUT $COM ${EXTRA:-} > $OUT/known_$c.log 2>&1; rc=$?; [ $rc -ne 0 ] && rcall=1
  echo "$(date -Is) CASE $c rc=$rc wall_s=$(( $(date +%s) - t )) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h '^KNOWN_' $OUT/known_$c.log | tail -1)" | tee -a $OUT/progress.txt
done
echo "$(date -Is) S3_KNOWN_DONE rcall=$rcall wall_s=$(( $(date +%s) - T0 )) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)" | tee -a $OUT/progress.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit 0
