#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=rs_k1b_prep
#SBATCH -p cluster
#SBATCH -c 32
#SBATCH --hint=nomultithread
#SBATCH --mem=250G
#SBATCH --time=04:00:00
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/reachable_share/k1b_prep/slurm/%x-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/reachable_share/k1b_prep; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/rshare; OUT=/scratch/a/A.Otaifi/reachable_share/k1b
NT=${SLURM_CPUS_PER_TASK:-8}; export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/exact_tables_6x6/numba_cache_d
mkdir -p $OUT $R/slurm; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; (cd $C; git rev-parse HEAD; sha256sum rs_k1b_prep.py); } >> $R/run_metadata.txt
cd $C; python3 rs_k1b_prep.py $OUT ${NPAIR:-12} ${NC:-60000} ${NAB:-60000} > $R/stdout_prep.txt 2>&1; rc=$?
echo "K1B_PREP EXIT $rc" >> $R/stdout_prep.txt; exit $rc
