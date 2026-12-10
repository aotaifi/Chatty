#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=36:00:00
#SBATCH -c 64
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH -p cluster
#SBATCH --job-name=fit8
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_8x8_fitK/slurm/%x-%j.out
# ppsum_8x8_fitK: T symmetric pair products fitted to K on K's Born rows (8x8). usage: sbatch --export=ALL,MODE=known|shuffle|vmc|fit,T=<n> fit8.sbatch
# known = fit8.py known (pipeline + T=1 zero steps) + kA1.py (K's A1 weight, 64000 held-out rows) + the shuffled-target broken version (T=1, 10 it).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_8x8_fitK; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/ppsum8
DAT=/scratch/a/A.Otaifi/ppsum_8x8_fitK_data
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1
export DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md
MODE=${MODE:-}; T=${T:-}
O=$R/fit8_${MODE}${T:+_T$T}.stdout
{ echo "job=${SLURM_JOB_ID:-x} mode=$MODE T=$T host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py); } >> $R/run_metadata.txt
cd $C
rc=0
if [ "$MODE" = known ]; then
  source /project/theorie/a/A.Otaifi/ai-env/bin/activate
  [ -f $R/known.json ] || python3 fit8.py known $R $DAT >> $O 2>&1 || rc=$?
  ( deactivate 2>/dev/null; JAX_PLATFORMS=cpu /project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python kA1.py $R/kA1_64k.json 64000 >> $O 2>&1 ) || rc=$?
  BUDGET_CORE_H=30 python3 fit8.py fit $R $DAT 1 --shuffle >> $O 2>&1 || rc=$?
elif [ "$MODE" = vmc ]; then
  source /project/theorie/a/A.Otaifi/ai-env/bin/activate
  CAP_CORE_H=${CAP_CORE_H:-380} python3 vmc8.py $R hill pp_id pp_sym fit_T1 >> $O 2>&1 || rc=$?
elif [ "$MODE" = shuffle ]; then
  source /project/theorie/a/A.Otaifi/ai-env/bin/activate
  BUDGET_CORE_H=30 python3 fit8.py fit $R $DAT 1 --shuffle >> $O 2>&1 || rc=$?
elif [ "$MODE" = fit ]; then
  source /project/theorie/a/A.Otaifi/ai-env/bin/activate
  case $T in 1) B=80;; 3) B=500;; 5) B=1200;; *) B=1500;; esac
  BUDGET_CORE_H=${BUDGET_CORE_H:-$B} python3 fit8.py fit $R $DAT $T >> $O 2>&1 || rc=$?
else
  echo "unknown MODE '$MODE'" >> $O; rc=2
fi
echo "FIT8 EXIT $rc" >> $O; exit $rc
