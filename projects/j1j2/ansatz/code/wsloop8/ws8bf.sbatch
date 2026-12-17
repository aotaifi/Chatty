#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=bfscore
#SBATCH --time=14:00:00
#SBATCH -p cluster
#SBATCH -c 32
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/backflow_score/slurm/%x-%j.out
# ADAPTIVE BACKFLOW SCORE (item 92d): stage 1 build (resumable) then stage 2 score.  Existing psi_3 and rows; CPU; no training.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/backflow_score; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; DAT=/scratch/a/A.Otaifi/wsloop_8x8_data/backflow_score
NT=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=$DAT/numba_cache
mkdir -p $DAT $R/slurm; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; git rev-parse HEAD; sha256sum ws8bf_*.py); } >> $R/run_metadata.txt
cd $C; rc=0
python3 ws8bf_build.py $DAT $R >> $R/stdout_build.txt 2>&1 || rc=$?
if [ $rc -eq 0 ]; then
  python3 ws8bf_score.py $DAT $R >> $R/stdout_score.txt 2>&1 || rc=$?
  python3 ws8pb_build.py $DAT $R >> $R/stdout_pbbuild.txt 2>&1 || rc=$?
  [ -f $DAT/pb_meta.npz ] && { python3 ws8pb_score.py $DAT $R >> $R/stdout_pbscore.txt 2>&1 || rc=$?; }
fi
echo "BF EXIT $rc" >> $R/stdout_score.txt; exit $rc
