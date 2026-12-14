#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=06:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cip
#SBATCH --job-name=fg1tab
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad/slurm/%x-%j.out
# fngrad job 1: exact-table side (fg_tables.py) for A and PA, two processes x 8 threads on one node, tables read in place (mmap).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fngrad_data
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=8 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fg
mkdir -p $R/slurm $OUT
{ echo "job=${SLURM_JOB_ID:-x} fg1 host=$(hostname) start=$(date -Is)"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 fg_tables.py A $DAT $OUT $R >> $R/fg1_A.stdout 2>&1 &
p1=$!; sleep 60
python3 fg_tables.py PA $DAT $OUT $R >> $R/fg1_PA.stdout 2>&1 &
p2=$!
rc=0; for p in $p1 $p2; do wait $p || rc=$?; done
echo "FG1 EXIT $rc" >> $R/fg1_A.stdout; exit $rc
