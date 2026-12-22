#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=12:00:00
#SBATCH -c 64
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cluster
#SBATCH --job-name=imit6
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/slurm/%x-%j.out
# imitation loop 6x6 parts (i) known cases and (ii) ARM F round 1 from s2 with two GN iterations (il_drive6.py); resumable by stage.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/imitation6
DAT=/scratch/a/A.Otaifi/symK_6x6_data; BOUT=/scratch/a/A.Otaifi/fnslope_pp_data; OUT=/scratch/a/A.Otaifi/imitation6_data
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fs OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 NUMBA_NUM_THREADS=64
mkdir -p $R/slurm $OUT
{ echo "job=${SLURM_JOB_ID:-x} il6 host=$(hostname) start=$(date -Is)"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 il_drive6.py $DAT $BOUT $OUT $R >> $R/il_drive6.stdout 2>&1; rc=$?
echo "IMITATION6 EXIT $rc" >> $R/il_drive6.stdout; exit $rc
