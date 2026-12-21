#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=05:00:00
# generic K5 python step on one GPU: env STEP = a shell string run after the environment setup (python is $PY, code dir $C, run dir $R, snapshot dir $SNAP); output goes to the log named in the string.
# usage: tools/submit.sh RUN k5_job.sbatch --partition=cip --gres=gpu:a40-16gb:1 --export=ALL,STEP='...' --time=HH:MM:SS --job-name=NAME --output=RUN/slurm/%x-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k5}; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/k5; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; mkdir -p $R/jaxcache
export GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is) STEP=$STEP"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $C/k5lib.py $C/k5_prep.py $C/k5_fit.py; } >> $R/job_meta.txt
cd $SNAP/ansatz; eval "$STEP"; rc=$?
echo "$(date -Is) JOB_DONE id=${SLURM_JOB_ID:-} rc=$rc STEP=$STEP" >> $R/jobs_done.txt; exit $rc
