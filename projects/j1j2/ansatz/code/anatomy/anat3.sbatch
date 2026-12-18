#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH -c 32
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH -p cluster
#SBATCH --job-name=anat3
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/anatomy/s3/%x-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/anatomy; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/anatomy; SD=/scratch/a/A.Otaifi/wsloop_8x8_data/anatomy
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_anat OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
{ echo "job=${SLURM_JOB_ID:-x} anat3 start=$(date -Is)"; (cd $C; sha256sum anat_null.py; git rev-parse HEAD); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate; cd $C
( python3 anat_null.py 8 $SD >> $R/s3/n8.stdout 2>&1; echo "N8 EXIT $?" >> $R/s3/n8.stdout ) &
( python3 anat_null.py 6 $SD >> $R/s3/n6.stdout 2>&1; echo "N6 EXIT $?" >> $R/s3/n6.stdout ) &
wait
cp $SD/null_modes_*.json $R/
