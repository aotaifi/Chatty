#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=16:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cluster
#SBATCH --job-name=fnspecPA
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnspecific/slurm/%x-%j.out
# FN-specific step, network PA: known case along d_F (previous best t), then exact line along the residual direction r (ridge 1e-5), 3 points (+ nothing else).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnspecific; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad; ON=/scratch/a/A.Otaifi/fnspecific_data
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fs OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16
mkdir -p $R/slurm
{ echo "job=${SLURM_JOB_ID:-x} fsn_PA host=$(hostname) start=$(date -Is)"; (cd $C; sha256sum fs_*.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 fs_neteval.py PA $ON $R 1e-05 3 known >> $R/fs_net_PA.stdout 2>&1 || { echo "FNSPEC EXIT PA known failed" >> $R/fs_net_PA.stdout; exit 4; }
BUDGET_CH=100 python3 fs_neteval.py PA $ON $R 1e-05 3 >> $R/fs_net_PA.stdout 2>&1; rc=$?
echo "FNSPEC EXIT $rc" >> $R/fs_net_PA.stdout; exit $rc
