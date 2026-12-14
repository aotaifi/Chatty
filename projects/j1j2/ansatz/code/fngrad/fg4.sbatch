#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=08:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cip
#SBATCH --job-name=fg4lazy
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad/slurm/%x-%j.out
# fngrad job 4 (item 4b): lazy-sweep Jacobi gradient estimates. (a) fg_lazy.py for A and PA (two processes x 8 threads, tables in place); (b) fg_acc2.py (O moments of G_m over the item-1 sample), then fg_solve4b.py.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fngrad_data
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fg
{ echo "job=${SLURM_JOB_ID:-x} fg4 host=$(hostname) start=$(date -Is)"; lscpu | grep 'Model name'; } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 fg_lazy.py A $DAT $OUT $R >> $R/fg4_lazy_A.stdout 2>&1 &
p1=$!; sleep 60
python3 fg_lazy.py PA $DAT $OUT $R >> $R/fg4_lazy_PA.stdout 2>&1 &
p2=$!
rc=0; for p in $p1 $p2; do wait $p || rc=$?; done
[ $rc -eq 0 ] || { echo "FG4 EXIT lazy $rc" >> $R/fg4_lazy_A.stdout; exit $rc; }
python3 fg_acc2.py A $OUT >> $R/fg4_acc2_A.stdout 2>&1 &
p1=$!
python3 fg_acc2.py PA $OUT >> $R/fg4_acc2_PA.stdout 2>&1 &
p2=$!
for p in $p1 $p2; do wait $p || rc=$?; done
for ST in A PA; do python3 fg_solve4b.py $ST $OUT $R >> $R/fg4_solve_$ST.stdout 2>&1 || rc=$?; done
echo "FG4 EXIT $rc" >> $R/fg4_lazy_A.stdout; exit $rc
