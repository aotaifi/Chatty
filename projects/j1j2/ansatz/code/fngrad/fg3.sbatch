#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=14:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cip
#SBATCH --job-name=fg3eval
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad/slurm/%x-%j.out
# fngrad job 3: solve (fg_solve.py, cheap) then the exact evaluations (fg_eval.py), one process x 16 threads.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fngrad_data
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 NUMBA_NUM_THREADS=16 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fg BUDGET_CH=${BUDGET_CH:-300}
{ echo "job=${SLURM_JOB_ID:-x} fg3 host=$(hostname) start=$(date -Is) budget_core_h=$BUDGET_CH"; lscpu | grep 'Model name'; } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
for ST in A PA; do python3 fg_solve.py $ST $OUT $R ${EPS_RIDGE:-1e-6} >> $R/fg3_solve_$ST.stdout 2>&1 || exit 3; done
python3 fg_eval.py $DAT $OUT $R >> $R/fg3_eval.stdout 2>&1; rc=$?
echo "FG3 EXIT $rc" >> $R/fg3_eval.stdout; exit $rc
