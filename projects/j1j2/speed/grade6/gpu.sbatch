#!/bin/bash
#SBATCH --job-name=sp6_gpu
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0:25:00
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/gpu/gpu.log
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/gpu/gpu.err
set -u
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/speed/grade6; RUN=/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/gpu
echo "host $(hostname) job $SLURM_JOB_ID $(date '+%F %T')"; nvidia-smi -L 2>/dev/null
$PY -I $C/gpu_matvec.py $RUN; rc=$?; echo "exit $rc"; exit $rc
