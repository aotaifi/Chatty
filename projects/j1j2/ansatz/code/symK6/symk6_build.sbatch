#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=144G
#SBATCH -p cip
#SBATCH --job-name=symK6build
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/onestep_target/basis_rebuild/slurm/%x-%j.out
# rebuild of /scratch/a/A.Otaifi/symK_6x6_data (deleted 2026-12-24): only the build stage of symk6.sbatch (recipe REBUILD_symK_6x6_data.md)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/onestep_target/basis_rebuild; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/symK6
DAT=/scratch/a/A.Otaifi/symK_6x6_data
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_symk6
mkdir -p $NUMBA_CACHE_DIR
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py; git rev-parse HEAD); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
rc=0; python3 run6.py build 6 $DAT >> $R/build.stdout 2>&1 || rc=$?
echo "BUILD EXIT $rc" >> $R/build.stdout; exit $rc
