#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=05:00:00
#SBATCH --array=0-2
#SBATCH -c 12
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH -p cluster
#SBATCH --job-name=pp6_opt
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/opt/slurm/%x-%A_%a.out
# pp6_exact step 1: exact-energy optimisation of the translation-invariant singlet pair product, one boundary choice per task
# (0 = pp, 1 = pa, 2 = aa; ap = pa rotated, checked in known_pp). Task 0 first runs the pair-product known case (jax venv).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/opt; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/pp6_exact
NT=${SLURM_CPUS_PER_TASK:-16}; TASK=${SLURM_ARRAY_TASK_ID:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu GUARD_S=14400
BCS=(pp pa aa); BC=${BCS[$TASK]}; O=$R/opt_${BC}.stdout
{ echo "job=${SLURM_ARRAY_JOB_ID:-x}_$TASK bc=$BC host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py); } >> $R/run_metadata.txt
cd $C
if [ "$TASK" = 0 ] && [ ! -f $R/known_pp.json ]; then
  /project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python known_pp.py $R/known_pp.json >> $O 2>&1
fi
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
python3 opt.py $R $BC dwave 10 >> $O 2>&1
rc=$?; echo "OPT TASK $BC EXIT $rc" >> $O; exit $rc
