#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=06:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=120G
#SBATCH -p cluster
#SBATCH --job-name=fnslope3
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/slurm/%x-%j.out
# stage 3: noise at ridge 1e-5 with the tail truncation pushed to 1e7 configurations (output noise_1e-05_ext.json)
set -uo pipefail
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fnslope_pp_data
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fs OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16 OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
{ echo "job=${SLURM_JOB_ID:-x} fs3 host=$(hostname) start=$(date -Is)"; (cd $C; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
FS_KK=10000000 FS_SUF=_ext python3 fs_noise.py $DAT $OUT $R 1e-05 >> $R/fs_noise_ext.stdout 2>&1; rc=$?
echo "FNSLOPE EXIT $rc" >> $R/fs_noise_ext.stdout; exit $rc
