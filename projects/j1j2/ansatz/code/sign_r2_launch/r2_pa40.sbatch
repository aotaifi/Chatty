#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_low_gpu_a40
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --job-name=pp8s_r2
#SBATCH --output=/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sign_r2/logs/pa40-%A_%a.out
# Round-2 sign table, Paderborn gpu_a40 copy of code/r2_small.sbatch (same units).  Rate: T1000 GPU 24.6 rows/s at chunk 128 (host-bound) -> A40 >= that, ~1.5 h per unit against 6 h.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export ROOT=/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sign_r2 PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python OUTC=/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sign_r2/copies/pa40 CHUNK=256
bash $ROOT/code/r2_unit.sh ${SLURM_ARRAY_TASK_ID:?array task}; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,TotalCPU,State -P >> $OUTC/run_metadata_${SLURM_ARRAY_TASK_ID}.txt 2>/dev/null
exit $rc
