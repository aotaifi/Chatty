#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=rs_pilot
#SBATCH -p small
#SBATCH -c 1
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/reachable_share/pilot/slurm/%x-%A_%a.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/reachable_share/pilot; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/rshare
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/reachable_share/numba_cache_pilot
mkdir -p $NUMBA_CACHE_DIR
ST=(p2 p1k4 p1k5); S=${ST[$SLURM_ARRAY_TASK_ID]}
if [ $S = p2 ]; then PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; else PY=/project/theorie/a/A.Otaifi/ai-env/bin/python; fi
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID host=$(hostname) $(date -Is)" >> $R/run_metadata.txt
cd $C; $PY rs_tau.py $S $R > $R/stdout_$S.txt 2>&1
