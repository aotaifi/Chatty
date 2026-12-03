#!/bin/bash
#SBATCH --job-name=exp1_targets
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1/targets/slurm-%j.out
#SBATCH --error=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1/targets/slurm-%j.err
# EXPERIMENT 1: pool targets of S (E_L[g_S], Re ln S, s(x) on every S1 pool row; exp1_targets.py).  Measured: the same lemma pass on the S1 pool took 36.5 min on a full A40 (job 18324580); no lr/sg storage here.  Needs no constants (EL stored; u formed later).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; R=/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1; OUT=$R/targets
export S1_PROD8=$R/inputs/params_S.npz S1_PROD8_SHA=0ae7ca5b1f72a69bbf7cacd91177a26adbd69f45f565359b71454c5c87f0c355 S1_CONSTS=$R/inputs/consts_w.json
{ echo "job_id=${SLURM_JOB_ID}"; echo "host=$(hostname)"; echo "started=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } >> $OUT/run_metadata.txt
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $OUT/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/run_metadata.txt; exit 3; }
( cd $R/code && sha256sum -c $R/code_sha256.txt >> $OUT/run_metadata.txt 2>&1 ) || { echo "code sha mismatch" >> $OUT/run_metadata.txt; exit 3; }
cd $R/code
$PY exp1_targets.py $OUT --chunk 500 > $OUT/targets.log 2>&1; rc=$?
echo "exp1_targets_exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt
exit $rc
