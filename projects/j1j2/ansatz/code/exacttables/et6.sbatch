#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=et6
#SBATCH -p cluster
#SBATCH -c 48
#SBATCH --hint=nomultithread
#SBATCH --mem=90G
#SBATCH --time=09:20:00
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables/six/slurm/%x-%j.out
# EXACT TABLES item 3 at exact 6x6 (seed frame); resumable (G_ckpt in DAT).  ET6_MODE=bench: slice timing only.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=$SLURM_SUBMIT_DIR; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/exacttables; DAT=/scratch/a/A.Otaifi/exact_tables_6x6
NT=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=$DAT/numba_cache
mkdir -p $DAT $R/slurm; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT mode=${ET6_MODE:-run}"; lscpu | grep 'Model name'; (cd $C; git rev-parse HEAD; sha256sum et6_*.py); } >> $R/run_metadata.txt
cd $C; rc=0
if [ "${ET6_MODE:-run}" = bench ]; then
  for m in 8 12; do ET6_M=$m python3 et6_pass.py $DAT $R --bench 2048 >> $R/stdout_bench.txt 2>&1 || rc=$?; done
else
  python3 et6_pass.py $DAT $R >> $R/stdout_pass.txt 2>&1 || rc=$?
  [ $rc -eq 0 ] && { python3 et6_post.py $DAT/G.npz $R/et6_results.json >> $R/stdout_post.txt 2>&1 || rc=$?; }
fi
echo "ET6 EXIT $rc" >> $R/stdout_pass.txt; exit $rc
