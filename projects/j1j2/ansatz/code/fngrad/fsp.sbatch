#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=10:00:00
#SBATCH -c 32
#SBATCH --hint=nomultithread
#SBATCH --mem=160G
#SBATCH -p cluster
#SBATCH --job-name=fnspecpp
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnspecific/slurm/%x-%j.out
# FN-specific step, pair product: g_V = 2 Cov(O, E_L) exact (extra vector H psi in the orbit pass), r = d_F - proj_S d_V, exact lines along r at ridge 1e-5 and 1e-6, known case along d_F at t = 0.1556 (ridge 1e-5).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnspecific; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/fngrad
DAT=/scratch/a/A.Otaifi/symK_6x6_data; OUT=/scratch/a/A.Otaifi/fnslope_pp_data; MOM=$OUT/hvmom; PRE=/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp
export PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_fs OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 NUMBA_NUM_THREADS=16
mkdir -p $R/slurm $MOM
{ echo "job=${SLURM_JOB_ID:-x} fsp host=$(hostname) start=$(date -Is)"; (cd $C; sha256sum fs_*.py; git rev-parse HEAD 2>/dev/null); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
[ -f $OUT/hv.npz ] || python3 fs_hv.py $DAT $OUT $PRE >> $R/fs_hv.stdout 2>&1 || { echo "FNSPEC EXIT hv failed" >> $R/fs_hv.stdout; exit 4; }
pids=()
for i in 0 1; do
  if [ ! -f $MOM/pass_done_$i ]; then
    ( PART=$i/2 FS_GX=$OUT/hv.npz FS_MOM=$MOM BUDGET_CH_RANGE=30 python3 fs_pass.py $DAT $OUT $PRE >> $R/fs_pass_$i.stdout 2>&1 && touch $MOM/pass_done_$i ) &
    pids+=($!)
  fi
done
for p in "${pids[@]}"; do wait $p; done
for i in 0 1; do [ -f $MOM/pass_done_$i ] || { echo "FNSPEC EXIT pass $i failed" >> $R/fs_pass_0.stdout; exit 5; }; done
[ -f $R/vsolve.json ] || python3 fs_vsolve.py $OUT $MOM $R >> $R/fs_vsolve.stdout 2>&1 || { echo "FNSPEC EXIT vsolve failed" >> $R/fs_vsolve.stdout; exit 6; }
pids=()
( FS_KNOWN=$PRE/line_1e-05.json FS_TAG=_known python3 fs_line.py $DAT $OUT $R 1e-05 4 >> $R/fs_line_known.stdout 2>&1
  FS_DIRS=$OUT/dirs_r.npz FS_SOLVE=$R/solve_r.json FS_TAG=_r FS_T1=0.1556 BUDGET_CH=60 python3 fs_line.py $DAT $OUT $R 1e-05 4 >> $R/fs_line_1e-05_r.stdout 2>&1 ) & pids+=($!)
( FS_DIRS=$OUT/dirs_r.npz FS_SOLVE=$R/solve_r.json FS_TAG=_r FS_T1=0.1246 BUDGET_CH=48 python3 fs_line.py $DAT $OUT $R 1e-06 4 >> $R/fs_line_1e-06_r.stdout 2>&1 ) & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait $p || rc=$?; done
echo "FNSPEC EXIT $rc" >> $R/fs_line_known.stdout; exit $rc
