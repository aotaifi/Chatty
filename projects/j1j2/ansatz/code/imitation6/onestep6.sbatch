#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=03:00:00
#SBATCH -c 8
#SBATCH --hint=nomultithread
#SBATCH --mem=80G
#SBATCH -p cip
#SBATCH --job-name=onestep6
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/onestep_target/slurm/%x-%j.out
# one-step target at exact 6x6 (il_onestep6.py): h = L_B g_E, h_A = L_A g_E, raw and f-tangent-projected cosines and shares
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/onestep_target; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/imitation6
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_onestep6 TBLK_THREADS=4
mkdir -p $NUMBA_CACHE_DIR
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum il_onestep6.py il_growthscore.py; git rev-parse HEAD); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
rc=0; python3 il_onestep6.py $R >> $R/onestep6.stdout 2>&1 || rc=$?
echo "ONESTEP6 EXIT $rc" >> $R/onestep6.stdout; exit $rc
