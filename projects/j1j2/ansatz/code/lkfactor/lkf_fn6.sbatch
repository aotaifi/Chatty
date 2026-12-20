#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=02:30:00
#SBATCH -c 40
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cluster
#SBATCH --job-name=lkf_fn6
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables_kept/fn6/slurm/%x-%j.out
# exact 6x6 FN of rpT1_pp and kept Lanczos factors: (i) own-amplitude FN in the 126M sector (24 threads), (ii) 4 signs-only floors (fn_floor.py, 4 threads each). CPU.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/exact_tables_kept/fn6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/lkfactor
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_lkf NUMBA_NUM_THREADS=24 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p $R/slurm
{ echo "job=${SLURM_JOB_ID:-x} lkf_fn6 host=$(hostname) start=$(date -Is)"; (cd $C; sha256sum lkf_fn6.py ../fn_floor.py ../bond_split.py ../delta0.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
python3 $C/lkf_fn6.py $R > $R/fn6.stdout 2>&1; echo "LKFFN6 EXIT $?" >> $R/fn6.stdout
