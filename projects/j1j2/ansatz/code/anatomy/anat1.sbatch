#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=06:00:00
#SBATCH -c 64
#SBATCH --hint=nomultithread
#SBATCH --mem=120G
#SBATCH -p cluster
#SBATCH --job-name=anat1
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/anatomy/slurm/%x-%j.out
# LOST PART ANATOMY stage 1: bond pieces of psi_3 (8x8), psi_4 (8x8), 6x6 exact-table rows, exact 6x6 tangent share.  CPU only, existing states and rows.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/anatomy; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/anatomy; SD=/scratch/a/A.Otaifi/wsloop_8x8_data/anatomy
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_anat OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p $R/slurm $SD
{ echo "job=${SLURM_JOB_ID:-x} anat1 host=$(hostname) start=$(date -Is)"; lscpu | grep 'Model name'; (cd $C; sha256sum anat_*.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
( NUMBA_NUM_THREADS=16 python3 anat_pieces.py psi3 $SD >> $R/anat_psi3.stdout 2>&1; echo "PSI3 EXIT $?" >> $R/anat_psi3.stdout ) &
( NUMBA_NUM_THREADS=32 python3 anat_pieces.py psi4 $SD >> $R/anat_psi4.stdout 2>&1; echo "PSI4 EXIT $?" >> $R/anat_psi4.stdout ) &
( NUMBA_NUM_THREADS=14 python3 anat_pieces.py six $SD >> $R/anat_six.stdout 2>&1; echo "SIX EXIT $?" >> $R/anat_six.stdout ) &
( NUMBA_NUM_THREADS=2 python3 anat_six_exact.py $SD/six_exact_tangent.json >> $R/anat_six_exact.stdout 2>&1; echo "SIXEXACT EXIT $?" >> $R/anat_six_exact.stdout ) &
wait
cp $SD/*.json $R/ 2>/dev/null
echo "ANAT1 DONE $(date -Is)" >> $R/anat_psi3.stdout
