#!/bin/bash
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --job-name=r2mom
# Born rows of the pure PP (stageA signB pool, 131072 rows, same params 0605d988) -> P_m(x), m <= 3 (pp_hop3_born_px.py), then CPU analysis (pp_hop3_lanczos.py).
# Partition/gres/time are given on the sbatch line by tools/submit.sh; run dir = runs/j1j2/pp8_pure/r2_grades/mom
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
S=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/r2_grades; RUN=$S/mom; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$S/jaxcache_mom JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; (cd $S/code && sha256sum pp_hop3*.py); sha256sum $S/inputs/pp_params_final.npz $S/inputs/pool_PP_born.npz; } > $RUN/run_metadata.txt 2>&1
(cd $S/code && $PY pp_hop3_born_px.py $RUN --pp $S/inputs/pp_params_final.npz --pool $S/inputs/pool_PP_born.npz --nrows ${NROWS:-65536}) > $RUN/px.log 2>&1; rc=$?
if [ $rc -eq 0 ]; then
  python3 $S/code/pp_hop3_lanczos.py $RUN/px.npz $S/inputs/pp_consts.json --out $RUN/lanczos.json --nboot 4000 > $RUN/lanczos.log 2>&1; rc=$?
fi
echo "$(date -Is) MOM_DONE rc=$rc $(tail -1 $RUN/px.log | cut -c1-200)" >> $RUN/px.log
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $RUN/run_metadata.txt 2>/dev/null
exit $rc
