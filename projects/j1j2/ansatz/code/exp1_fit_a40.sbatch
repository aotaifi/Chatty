#!/bin/bash
#SBATCH --job-name=exp1_fit
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1/fit/slurm-%j.out
#SBATCH --error=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1/fit/slurm-%j.err
# EXPERIMENT 1: (1) linear-share check of the pool target (ADDITION 1; stops here if the copy-net share is < 0.1), (2) reach-0 copy fit, (3) shuffled-target fit (BROKEN arm), (4) c0_theta.npy.
# Needs targets/ (exp1_targets.py DONE) and inputs/consts_S.json (the constants job).  ARCHITECTURE: exp1_c0_net.py is a PLACEHOLDER (ARCH printed in the log): replace it with the 6x6 worker's named architecture BEFORE submitting this job.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; R=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1; OUT=$R/fit; I=$R/inputs
export S1_PROD8=$I/params_S.npz S1_PROD8_SHA=0ae7ca5b1f72a69bbf7cacd91177a26adbd69f45f565359b71454c5c87f0c355 S1_CONSTS=$I/consts_S.json
{ echo "job_id=${SLURM_JOB_ID}"; echo "host=$(hostname)"; echo "started=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } >> $OUT/run_metadata.txt
[ -f $I/consts_S.json ] && grep -q "EXP1_TARGETS DONE" $R/targets/targets.log || { echo "inputs missing (consts_S.json / targets DONE)" >> $OUT/run_metadata.txt; exit 4; }
( cd $R/code && sha256sum -c $R/code_sha256.txt >> $OUT/run_metadata.txt 2>&1 ) || { echo "code sha mismatch" >> $OUT/run_metadata.txt; exit 3; }
cd $R/code
AL=$($PY -c "import json;print(json.load(open('$I/consts_S.json'))['alpha'])"); EE=$($PY -c "import json;print(json.load(open('$I/consts_S.json'))['E'])")
$PY exp1_linshare.py $R/targets $OUT/linshare.json --alpha $AL --E $EE --sets a,b --nmax_b 100000 --label "full pool, alpha_S E_S of consts_S.json" > $OUT/linshare.log 2>&1 || { echo "linshare failed" >> $OUT/run_metadata.txt; exit 5; }
SHARE_A=$($PY -c "import json;print(json.load(open('$OUT/linshare.json'))['sets']['a_copy_net_features_init']['r2_ho'])")
echo "LINSHARE a_copy_net_r2_ho=$SHARE_A $($PY -c "import json;r=json.load(open('$OUT/linshare.json'))['sets'];print('b_O_k_r2_ho=%s' % [v['r2_ho'] for k,v in r.items() if k.startswith('b_')][0])")" >> $OUT/progress.txt
if $PY -c "import sys;sys.exit(0 if float('$SHARE_A') >= 0.1 else 1)"; then
  printf '{"targets":"%s","consts":"%s","steps":55000,"name":"c0_real"}' $R/targets $I/consts_S.json > $OUT/spec_real.json
  printf '{"targets":"%s","consts":"%s","steps":55000,"name":"c0_shuffled","shuffle":true}' $R/targets $I/consts_S.json > $OUT/spec_shuf.json
  $PY exp1_c0_fit.py $OUT/real $OUT/spec_real.json > $OUT/fit_real.log 2>&1; rc1=$?
  $PY exp1_c0_fit.py $OUT/shuf $OUT/spec_shuf.json > $OUT/fit_shuf.log 2>&1; rc2=$?
  [ $rc1 -eq 0 ] && cp $OUT/real/theta_last.npy $OUT/c0_theta.npy
  echo "FIT_DONE rc_real=$rc1 rc_shuf=$rc2 $(grep -h GATE_C0 $OUT/real/progress.txt | tail -1) | $(grep -h GATE_C0 $OUT/shuf/progress.txt | tail -1)" >> $OUT/progress.txt
  exit $rc1
else
  echo "FIT_DONE NOFIT copy-net linear share $SHARE_A < 0.1 (registered: no fit; the class question goes to FN-lead)" >> $OUT/progress.txt; exit 0
fi
