#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=08:00:00
#SBATCH -c 18
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cip
#SBATCH --job-name=ampstep6b
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/slurm/%x-%j.out
# part b of ampstep_6x6: item 61 star stage for A and PA (run_star.py) and the pair-product surrogate arms rerun with the E_L zero guard (run.py ARMS=arm3c3,arm3c8 -> pp_arm3/).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/ampstep6
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/ampstep_6x6_data
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=6 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_amp
mkdir -p $R/pp_arm3
{ echo "jobB=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is)"; (cd $C; sha256sum *.py) ; } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 run_star.py A $DAT $R >> $R/star_A.stdout 2>&1 &
p1=$!; sleep 45
python3 run_star.py PA $DAT $R >> $R/star_PA.stdout 2>&1 &
p2=$!; sleep 45
ARMS=arm3c3,arm3c8 BUDGET_CH=40 python3 run.py PP $DAT $OUT $R/pp_arm3 >> $R/star_PPb.stdout 2>&1 &
p3=$!
rc=0; for p in $p1 $p2 $p3; do wait $p || rc=$?; done
echo "AMPSTEP6B EXIT $rc" >> $R/star_A.stdout; exit $rc
