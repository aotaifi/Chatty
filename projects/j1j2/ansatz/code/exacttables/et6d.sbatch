#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=et6d
#SBATCH -p cluster
#SBATCH -c 48
#SBATCH --hint=nomultithread
#SBATCH --mem=250G
#SBATCH --time=02:00:00
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables/sixd/slurm/%x-%j.out
# EXACT TABLES item D.  ET6D_MODE=bench|hpass|gram|all (default all: hpass then gram).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=$SLURM_SUBMIT_DIR; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/exacttables; DAT=/scratch/a/A.Otaifi/exact_tables_6x6
NT=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=$DAT/numba_cache_d
mkdir -p $R/slurm; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT mode=${ET6D_MODE:-all}"; (cd $C; git rev-parse HEAD; sha256sum et6d.py); } >> $R/run_metadata.txt
cd $C; rc=0; M=${ET6D_MODE:-all}
if [ "$M" = bench ]; then python3 et6d.py $DAT $R bench >> $R/stdout_bench.txt 2>&1 || rc=$?
else
  [ "$M" = all ] || [ "$M" = hpass ] && { python3 et6d.py $DAT $R hpass >> $R/stdout_hpass.txt 2>&1 || rc=$?; }
  [ $rc -eq 0 ] && { [ "$M" = all ] || [ "$M" = gram ]; } && { python3 et6d.py $DAT $R gram >> $R/stdout_gram.txt 2>&1 || rc=$?; }
fi
echo "ET6D EXIT $rc" >> $R/stdout_gram.txt; exit $rc
