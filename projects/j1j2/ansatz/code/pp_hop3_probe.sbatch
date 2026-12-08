#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-16gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=03:00:00
#SBATCH --job-name=hop3_probe
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/hop3_build/probe/slurm-%j.out
# 10-block RATE PROBE of the two-hop guide (pp_hop3_grade.py, mode Q2) of the pure pair product 8x8 on an A40-16Q slice; not a grade.
# Round-2 coefficients (round2_coeffs: a1 = alpha, E1 = consts E, a2 = -0.2 placeholder, E2 = -31.9012 = 64 x the VMC after one step); M 256, X0_pair_0, seed 3101; --maxsec 5400.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
RUN=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/hop3_build/probe; I=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs
C=$RUN/code; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export GFMC_M1_CODE=$C/m1 G8_PROD8=$I/pp_params_final.npz G8_PROD8_SHA=$(sha256sum $I/pp_params_final.npz | cut -d' ' -f1) G8_CONSTS=$I/pp_consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$RUN/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; (cd $C && sha256sum *.py m1/*.py); sha256sum $I/pp_params_final.npz $I/pp_consts.json $I/X0_pair_0.npy; } > $RUN/run_metadata.txt 2>&1
(cd $C && $PY pp_hop3_grade.py $RUN/Q2_0 --pp $I/pp_params_final.npz --consts $I/pp_consts.json --X0 $I/X0_pair_0.npy --round2 -0.2719568920508996,-31.782981881241973,-0.2,-31.9012 \
   --M 256 --blocks 10 --burn 0 --seed 3101 --maxsec 5400) > $RUN/probe.log 2>&1; rc=$?
echo "$(date -Is) PROBE_DONE rc=$rc $(grep -h 'COST stage grade' $RUN/Q2_0/progress.txt 2>/dev/null | tail -1 | cut -c1-250)" >> $RUN/probe.log
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $RUN/run_metadata.txt 2>/dev/null
exit $rc
