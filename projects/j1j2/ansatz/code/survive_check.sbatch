#!/bin/bash
# rundir=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_survive
#SBATCH --job-name=c6_survive
#SBATCH --partition=cip
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --mem=20G
#SBATCH --time=1:00:00
#SBATCH --no-requeue
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_survive/logs/%x_%j.log
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_survive/logs/%x_%j.err
# exact CPU, numpy streaming matvec (2 table passes). Sizing: login-node (load 30) 10 s per 131072-row chunk per vector; 121 chunks x 5 vector-passes = ~50 min loaded, expected < 30 min on cip.
set -u
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_survive
CODE=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
echo "host $(hostname) job $SLURM_JOB_ID $(date '+%F %T')"; sha256sum $CODE/survive_check.py
python3 -I $CODE/survive_check.py $RUN; rc=$?; echo "survive_check exit $rc"; exit $rc
