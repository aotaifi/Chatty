#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=12:00:00
#SBATCH -c 64
#SBATCH --hint=nomultithread
#SBATCH --mem=250G
#SBATCH -p cluster
#SBATCH --job-name=fnslope2
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/slurm/%x-%j.out
# stage 2 of the FN-slope step (job 18723532 finished base, lazy, pass, solve, lines at 1e-5 and 1e-6 with 4 points, noise at 1e-5; line 1e-4 died on a label bug '1e-04' vs '0.0001').
# Here: extra bracket points for 1e-5 and 1e-6 (protocol: >= 4 bracketing step sizes + confirming point), full line at 1e-4, noise with tail truncation at the three ridges.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fnslope_pp_data
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fs OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
{ echo "job=${SLURM_JOB_ID:-x} fs2 host=$(hostname) start=$(date -Is)"; (cd $C; sha256sum fs_*.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
pids=()
FS_EXTRA=0.13,0.18 NUMBA_NUM_THREADS=16 BUDGET_CH=90 python3 fs_line.py $DAT $OUT $R 1e-05 6 >> $R/fs_line_1e-05.stdout 2>&1 & pids+=($!)
FS_EXTRA=0.11,0.14 NUMBA_NUM_THREADS=16 BUDGET_CH=90 python3 fs_line.py $DAT $OUT $R 1e-06 6 >> $R/fs_line_1e-06.stdout 2>&1 & pids+=($!)
NUMBA_NUM_THREADS=16 BUDGET_CH=90 python3 fs_line.py $DAT $OUT $R 0.0001 6 >> $R/fs_line_0.0001.stdout 2>&1 & pids+=($!)
( for r in 1e-05 0.0001 1e-06; do NUMBA_NUM_THREADS=16 python3 fs_noise.py $DAT $OUT $R $r >> $R/fs_noise.stdout 2>&1 || exit 1; done ) & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
echo "FNSLOPE EXIT $rc" >> $R/fs_line_1e-05.stdout; exit $rc
