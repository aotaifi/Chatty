#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=08:00:00
#SBATCH -c 8
#SBATCH --hint=nomultithread
#SBATCH --mem=256G
#SBATCH -p cluster
#SBATCH --job-name=pp6_rounds
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/rounds/slurm/%x-%j.out
# pp6_exact step 2: loop arm vs Lanczos arm, rounds 0-4, exact; FN solves as 4 parallel processes (each ~30-45 GB, unmeasured: maxrss recorded).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/rounds; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/pp6_exact
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1
O=$R/rounds.stdout
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
python3 rounds.py /project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/opt $R /scratch/a/A.Otaifi/pp6_exact_data 4 >> $O 2>&1
rc=$?; echo "ROUNDS EXIT $rc" >> $O; exit $rc
