#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=03:00:00
# pure-PP 8x8 stage A, theorie cip copy (any A40 card or slice): array task = unit (0 = P0 chains 0-7 + part B sign tables; 1-8 = X1 chain unit-1), code/pp8s_unit.sh.
# usage: tools/submit.sh RUN code/pp8s_cip.sbatch --array=0-8 --job-name=pp8s_cip --output=RUN/copies/cip/slurm-%A_%a.out   (RUN = runs/j1j2/pp8_pure/stageA)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export ROOT=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA PLACE=cip PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export OUTC=$ROOT/copies/cip JAXC=$ROOT/jaxcache_cip
mkdir -p $OUTC $JAXC
bash $ROOT/code/pp8s_unit.sh ${SLURM_ARRAY_TASK_ID:?array task}; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUTC/unit_${SLURM_ARRAY_TASK_ID}/run_metadata.txt 2>/dev/null
exit $rc
