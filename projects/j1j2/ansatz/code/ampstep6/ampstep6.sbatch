#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=26:00:00
#SBATCH -c 18
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cip
#SBATCH --job-name=ampstep6
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/slurm/%x-%j.out
# ampstep_6x6: amplitude-only steps at fixed signs on the exact 6x6 T x flip tables (symK_6x6 tables, read in place, mmap). Three processes (A, PA, PP), 6 threads each.
# each process has BUDGET_CH core-hours (arms stop at their allotments); resume: arms are not resumable, rerun with ARMS=... only for missing arms.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/ampstep6
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/ampstep_6x6_data
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=6 PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_amp BUDGET_CH=${BUDGET_CH:-135}
mkdir -p $NUMBA_CACHE_DIR $R/slurm $OUT
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=${SLURM_CPUS_PER_TASK:-?} budget_core_h_per_process=$BUDGET_CH"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
pids=""
for ST in A PA PP; do
  python3 run.py $ST $DAT $OUT $R >> $R/amp_$ST.stdout 2>&1 &
  echo "$ST pid $!" >> $R/pids.txt; pids="$pids $!"; sleep 45
done
rc=0; for p in $pids; do wait $p || rc=$?; done
echo "AMPSTEP6 EXIT $rc" >> $R/amp_A.stdout; exit $rc
