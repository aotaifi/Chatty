#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH -c 32
#SBATCH --hint=nomultithread
#SBATCH --mem=90G
#SBATCH -p cluster
#SBATCH --job-name=lkf_e6b
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables_kept/e6b/slurm/%x-%j.out
# 6x6 first-round entry numbers of the kept Lanczos factor (2 matvecs on the stored exact psi). CPU.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables_kept/e6b; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/lkfactor
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_lkf NUMBA_NUM_THREADS=32 OPENBLAS_NUM_THREADS=4
mkdir -p $R/slurm
{ echo "job=${SLURM_JOB_ID:-x} lkf_e6b host=$(hostname) start=$(date -Is)"; (cd $C; sha256sum lkf_e6b.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
python3 $C/lkf_e6b.py /scratch/a/A.Otaifi/symK_6x6_data $R/e6b_two_strength.json > $R/e6b.stdout 2>&1; echo "LKFE6B EXIT $?" >> $R/e6b.stdout
