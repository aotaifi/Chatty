#!/bin/bash
#SBATCH --job-name=s3_nsum6
#SBATCH --partition=th-night
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/r6_nsum_known/out/known6.log
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/r6_nsum_known/out/known6.err
# Known cases (a), (b) of s3_targets --sign nsum on the 6x6 exact tables (s3_nsum_known6.py); code from the run's mirror (commit 56911cc).
set -u
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
R=/project/theorie/a/A.Otaifi/runs/j1j2/r6_nsum_known
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
echo "host $(hostname) job $SLURM_JOB_ID $(date -Is)"; (cd $R/code; sha256sum *.py)
python3 $R/code/s3_nsum_known6.py $R/out
rc=$?; echo "known6 exit $rc $(date -Is)"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P; exit $rc
