#!/bin/bash
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --no-requeue
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --job-name=pp8s_r2
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/logs/small-%A_%a.out
# Round-2 sign table of the pure 8x8 PP vs K, theorie CPU copy (race with Paderborn A40, code/r2_pa40.sbatch; watcher code/pp8s_r2_watch.sh).
# Array task 0 = K's rows (112,520), 1 = PP's rows (131,072).  Rate (2026-12-08, th-ws-7010m51, taskset 4 cores, 1024 rows incl. compile): 18.5 rows/s
# -> PP 131k rows ~2.0 h, K ~1.7 h, + direct check 50 rows ~2 min, against 8 h.  Memory: 1.31 GB MaxRSS (1024-row test) -> 8G.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp" JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export ROOT=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2 PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python OUTC=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/copies/small CHUNK=128
bash $ROOT/code/r2_unit.sh ${SLURM_ARRAY_TASK_ID:?array task}; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,TotalCPU,State -P >> $OUTC/run_metadata_${SLURM_ARRAY_TASK_ID}.txt 2>/dev/null
exit $rc
