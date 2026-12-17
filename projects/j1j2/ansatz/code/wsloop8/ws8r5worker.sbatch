#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=ws8r5w
#SBATCH --time=04:00:00
# task-pool worker with the ROUND 5 ops (ws8r5ops.py worker).  usage: tools/submit.sh RUN ws8r5worker.sbatch -p th-ws -c 6 --mem=8G --time=04:00:00 --array=0-89 --export=ALL,POOL=<dir>,IDLE_MIN=8
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; POOL=${POOL:?}
NT=${SLURM_CPUS_PER_TASK:-6}; export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/wsloop_8x8_data/numba_cache_w5_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p $NUMBA_CACHE_DIR; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
python3 $C/ws8r5ops.py worker $POOL ${IDLE_MIN:-8}; rc=$?; rm -rf $NUMBA_CACHE_DIR; exit $rc
