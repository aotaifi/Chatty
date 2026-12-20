#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=et6b
#SBATCH -p cluster
#SBATCH -c 48
#SBATCH --hint=nomultithread
#SBATCH --mem=120G
#SBATCH --time=09:20:00
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables/sixb/slurm/%x-%j.out
# EXACT TABLES item B: exact 6x6 class-A backflow dictionary Gram pass (resumable: B_ckpt in DAT).  ET6B_MODE=bench: slice timing only.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=$SLURM_SUBMIT_DIR; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/exacttables; DAT=/scratch/a/A.Otaifi/exact_tables_6x6
NT=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=$DAT/numba_cache_b
mkdir -p $R/slurm; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT mode=${ET6B_MODE:-run}"; (cd $C; git rev-parse HEAD; sha256sum et6b_*.py); } >> $R/run_metadata.txt
cd $C; rc=0
if [ "${ET6B_MODE:-run}" = bench ]; then python3 et6b_pass.py $DAT $R $DAT/shim --bench 2048 >> $R/stdout_bench.txt 2>&1 || rc=$?
else
  python3 et6b_pass.py $DAT $R $DAT/shim >> $R/stdout_pass.txt 2>&1 || rc=$?
  [ $rc -eq 0 ] && { python3 et6b_post.py $DAT $R/et6b_results.json /project/theorie/a/A.Otaifi/runs/j1j2/exact_tables/six/et6_results.json >> $R/stdout_post.txt 2>&1 || rc=$?; }
fi
echo "ET6B EXIT $rc" >> $R/stdout_pass.txt; exit $rc
