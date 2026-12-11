#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_low_gpu_a40
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=06:00:00
# symK_8x8 known cases on a Paderborn A40 (gpu_a40): array task 0 = unit T (bit identity + rates K vs PK), 1 = E (K short-run energy), 2 = F (PK short), 3 = B (broken full_permbroken short).
# usage (on Paderborn): cd $ROOT && sbatch --parsable --array=0-3 --job-name=symk_known --output=$ROOT/known/slurm/pdb-%A_%a.out code/symk_known_pdb_a40.sbatch
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export R=/scratch/hpc-prf-ppdmrg/hpcalot/symK_8x8 PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python KB=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_Kbase/code SITE=pdb
U=(T E F B); UNIT=${U[${SLURM_ARRAY_TASK_ID:?}]}
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" || exit 3
bash $R/code/symk_known_unit.sh $UNIT; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $R/known/pdb/meta_$UNIT.txt 2>/dev/null
exit $rc
