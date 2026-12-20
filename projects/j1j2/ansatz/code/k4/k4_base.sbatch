#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-16gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=03:00:00
# K4 baseline timing: EXISTING guides on psi_3 (8x8, 1024 images), same device, same walkers, same seed:
#   P0 = sgn(B)|B| (what r4/psi3_arm ran), X1 = mode K = Re[w B (1 + alpha_4 (E_L - E_4))] (the attached step t, existing two-swap lemma kernel, f64).
# usage: tools/submit.sh RUN k4_base.sbatch --time=03:00:00 --job-name=k4base --output=RUN/slurm/%x-%j.out ; env BLOCKS (default 10), ARMS (default "P0 X1")
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k4}; I=$R/inputs; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; BLOCKS=${BLOCKS:-10}; mkdir -p $R/base $R/jaxcache
export GFMC_M1_CODE=$SNAP/m1 G8_PROD8=$I/psi3_params.npz G8_PROD8_SHA=$(sha256sum $I/psi3_params.npz | cut -d' ' -f1) G8_CONSTS=$I/consts_k4.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $I/* $SNAP/ansatz/s3_grade.py $SNAP/ansatz/s3_lib.py; } >> $R/base/run_metadata.txt
cd $SNAP/ansatz
for ARM in ${ARMS:-P0 X1}; do
  D=$R/base/$ARM; mkdir -p $D
  $PY s3_grade.py $D --kind $ARM --params $I/psi3_params.npz --consts $I/consts_k4.json --X0 $I/X0_psi3end.npy --M 256 --blocks $BLOCKS --burn 0 --seed 3101 --wchunk 64 > $D/s3_grade.log 2>&1; rc=$?
  echo "$(date -Is) BASE_DONE arm=$ARM rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/base_done.txt
done
exit 0
