#!/bin/bash
#SBATCH --job-name=s3p_targets
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
# E_L of B_0 (params_00100) on the pool rows (s3p_targets.py; known case on 2000 M1 rows first), after the pool gate passes (checked here: aborts with exit 5 otherwise).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 OMP_NUM_THREADS=8
R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor; OUT=$R/targets/out; mkdir -p $OUT
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
{ echo job_id=${SLURM_JOB_ID}; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; (cd $C; sha256sum s3p_targets.py s1_8x8_lib.py pp2_lemma.py); } > $OUT/run_metadata.txt
bash $R/pool/code/gate_pool.sh > $OUT/pool_gate_recheck.txt 2>&1; grep -q 'S3P_POOL_GATE PASS' $OUT/pool_gate_recheck.txt || { echo "pool gate not PASS" >> $OUT/run_metadata.txt; exit 5; }
cd $C; $PY s3p_targets.py $OUT --chunk 500 --known 2000 > $OUT/stdout.txt 2>&1; rc=$?
echo "exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt; sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
