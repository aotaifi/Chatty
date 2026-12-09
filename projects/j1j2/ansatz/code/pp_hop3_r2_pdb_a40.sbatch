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
# 8x8 pure-PP round-2 grades, Paderborn gpu_a40: array task = unit index (mom parts 0-3, or chain 0-7), WHAT in {mom, loop, lan2} via --export=ALL,WHAT=...
# usage (on Paderborn): cd $ROOT && sbatch --parsable --array=0-7 --export=ALL,WHAT=loop --job-name=r2_loop --output=$ROOT/copies/pa40/slurm-%x-%A_%a.out code/pp_hop3_r2_pdb_a40.sbatch
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export ROOT=/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/r2_grades PLACE=pa40 PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
export OUTC=$ROOT/copies/pa40 JAXC=$ROOT/jaxcache_pa40
mkdir -p $OUTC $JAXC
bash $ROOT/code/pp_hop3_r2_unit.sh ${WHAT:?WHAT} ${SLURM_ARRAY_TASK_ID:?array task}; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUTC/maxrss_${WHAT}_${SLURM_ARRAY_TASK_ID}.txt 2>/dev/null
exit $rc
