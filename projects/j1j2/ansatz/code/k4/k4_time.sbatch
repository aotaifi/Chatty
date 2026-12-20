#!/bin/bash
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-16gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --time=02:00:00
# K4 kernel timing: GFMC blocks with the table guide, arms in $ARMS (p0 t), same walkers/seed as k4_base.sbatch.  usage: tools/submit.sh RUN k4_time.sbatch ... ; env BLOCKS (8)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k4}; I=$R/inputs; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/k4; SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; BLOCKS=${BLOCKS:-8}; mkdir -p $R/new $R/jaxcache
export GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP G8_PROD8=$I/psi3_params.npz G8_PROD8_SHA=$(sha256sum $I/psi3_params.npz | cut -d' ' -f1) G8_CONSTS=$I/consts_k4.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
{ echo "job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $C/k4lib.py $C/k4_chain.py; } >> $R/new/run_metadata.txt
for ARM in ${ARMS:-p0 t}; do
  D=$R/new/$ARM; mkdir -p $D; export K4_MODE=$ARM
  cd $SNAP/ansatz; $PY $C/k4_chain.py $D --kind P0 --params $I/psi3_params.npz --consts $I/consts_k4.json --X0 $I/X0_psi3end.npy --M 256 --blocks $BLOCKS --burn 0 --seed 3101 --wchunk 64 > $D/s3_grade.log 2>&1; rc=$?
  echo "$(date -Is) NEW_DONE arm=$ARM rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/new_done.txt
done
exit 0
