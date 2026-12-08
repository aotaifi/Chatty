#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_high_gpu_h100
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# pure-PP 8x8 stage A, Paderborn gpu_h100 copy: array task = unit (0 = P0 chains 0-7 + part B sign tables; 1-8 = X1 chain unit-1), code/pp8s_unit.sh.
# usage (on Paderborn): cd $ROOT && sbatch --parsable --array=0-8 --job-name=pp8s_ph100 --output=$ROOT/copies/ph100/slurm-%A_%a.out code/pp8s_pdb_h100.sbatch
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export ROOT=/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/stageA PLACE=ph100 PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
export OUTC=$ROOT/copies/ph100 JAXC=$ROOT/jaxcache_ph100
mkdir -p $OUTC $JAXC
bash $ROOT/code/pp8s_unit.sh ${SLURM_ARRAY_TASK_ID:?array task}; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUTC/unit_${SLURM_ARRAY_TASK_ID}/run_metadata.txt 2>/dev/null
exit $rc
