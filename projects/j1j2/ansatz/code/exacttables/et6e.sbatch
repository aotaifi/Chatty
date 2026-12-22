#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=et6e
#SBATCH -p cluster
#SBATCH -c 48
#SBATCH --hint=nomultithread
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables/sixd_classes/slurm/%x-%j.out
# sixd_classes: modes classes (pair class vectors at the A1 reps, resumable per chunk), moments, gram.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=$SLURM_SUBMIT_DIR; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/exacttables; DAT=/scratch/a/A.Otaifi/exact_tables_6x6
NT=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=$DAT/numba_cache_e
mkdir -p $R/slurm; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; (cd $C; git rev-parse HEAD; sha256sum et6e.py et6e_lib.py); } >> $R/run_metadata.txt
cd $C; rc=0
for M in classes moments gram; do python3 et6e.py $DAT $R $M >> $R/stdout_$M.txt 2>&1 || { rc=$?; break; }; done
echo "ET6E EXIT $rc" >> $R/stdout_gram.txt; exit $rc
