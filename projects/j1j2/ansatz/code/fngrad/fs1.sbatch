#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=20:00:00
#SBATCH -c 64
#SBATCH --hint=nomultithread
#SBATCH --mem=250G
#SBATCH -p cluster
#SBATCH --job-name=fnslope
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/slurm/%x-%j.out
# FN slope in the pair-product form, 6x6 exact tables (CPU).  One job, stages skip when their output exists (resume):
#  1 fs_base (64 thr)  1b fs_lazy (one-lazy-sweep slope vectors)  2 fs_pass 4 x 16 thr (orbit reps)  3 fs_solve  4 fs_line x3 ridges + fs_noise, 4 x 16 thr in parallel.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fnslope_pp_data
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fs OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
mkdir -p $R/slurm $OUT
{ echo "job=${SLURM_JOB_ID:-x} fs1 host=$(hostname) start=$(date -Is)"; lscpu | grep 'Model name'; (cd $C; sha256sum fs_*.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
if ! grep -q '"reproduced": true' $R/base.json 2>/dev/null; then
  NUMBA_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 python3 fs_base.py $DAT $OUT $R >> $R/fs_base.stdout 2>&1 || { echo "FNSLOPE EXIT base failed" >> $R/fs_base.stdout; exit 4; }
fi
[ -f $OUT/lazy.npz ] || NUMBA_NUM_THREADS=64 python3 fs_lazy.py $DAT $OUT $R >> $R/fs_lazy.stdout 2>&1 || { echo "FNSLOPE EXIT lazy failed" >> $R/fs_lazy.stdout; exit 7; }
pids=()
for i in 0 1 2 3; do
  if [ ! -f $OUT/pass_done_$i ]; then
    ( NUMBA_NUM_THREADS=16 PART=$i/4 BUDGET_CH_RANGE=45 python3 fs_pass.py $DAT $OUT $R >> $R/fs_pass_$i.stdout 2>&1 && touch $OUT/pass_done_$i ) &
    pids+=($!)
  fi
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
for i in 0 1 2 3; do [ -f $OUT/pass_done_$i ] || { echo "FNSLOPE EXIT pass $i failed" >> $R/fs_pass_0.stdout; exit 5; }; done
NUMBA_NUM_THREADS=16 python3 fs_solve.py $OUT $R >> $R/fs_solve.stdout 2>&1 || { echo "FNSLOPE EXIT solve failed" >> $R/fs_solve.stdout; exit 6; }
pids=()
NUMBA_NUM_THREADS=16 BUDGET_CH=135 python3 fs_line.py $DAT $OUT $R 1e-05 7 >> $R/fs_line_1e-05.stdout 2>&1 & pids+=($!)
NUMBA_NUM_THREADS=16 BUDGET_CH=90 python3 fs_line.py $DAT $OUT $R 1e-04 5 >> $R/fs_line_1e-04.stdout 2>&1 & pids+=($!)
NUMBA_NUM_THREADS=16 BUDGET_CH=90 python3 fs_line.py $DAT $OUT $R 1e-06 5 >> $R/fs_line_1e-06.stdout 2>&1 & pids+=($!)
NUMBA_NUM_THREADS=16 python3 fs_noise.py $DAT $OUT $R 1e-05 >> $R/fs_noise.stdout 2>&1 & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
echo "FNSLOPE EXIT $rc" >> $R/fs_line_1e-05.stdout; exit $rc
