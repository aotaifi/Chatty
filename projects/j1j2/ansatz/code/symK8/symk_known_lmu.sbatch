#!/bin/bash
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=02:30:00
# symK_8x8 known case unit T on a theorie A40: bit identity (K-baseline grade_hl K vs s3_grade X1 vs X1 --proj translations, seed 3101, 3 blocks) + s/block K vs PK (--proj full).
# usage: tools/submit.sh RUN/known RUN/code/symk_known_lmu.sbatch --job-name=symk_T_lmu --output=RUN/known/slurm/lmu-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export R=/project/theorie/a/A.Otaifi/runs/j1j2/symK_8x8 PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python KB=/scratch/a/A.Otaifi/j1j2_runs/r8x8_Kbase/code SITE=lmu
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" || exit 3
bash $R/code/symk_known_unit.sh T; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $R/known/lmu/meta_T.txt 2>/dev/null
exit $rc
