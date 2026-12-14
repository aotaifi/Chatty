#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=06:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH -p cip
#SBATCH --job-name=fg2acc
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad/slurm/%x-%j.out
# fngrad job 2: log-derivative moments over the importance sample (fg_acc.py), A and PA, two processes x 8 threads. Only R-free work: codes are in samples_*.npz.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fngrad; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad; OUT=/scratch/a/A.Otaifi/fngrad_data
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fg
{ echo "job=${SLURM_JOB_ID:-x} fg2 host=$(hostname) start=$(date -Is)"; lscpu | grep 'Model name'; } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 fg_acc.py A $OUT >> $R/fg2_A.stdout 2>&1 &
p1=$!
python3 fg_acc.py PA $OUT >> $R/fg2_PA.stdout 2>&1 &
p2=$!
rc=0; for p in $p1 $p2; do wait $p || rc=$?; done
echo "FG2 EXIT $rc" >> $R/fg2_A.stdout; exit $rc
