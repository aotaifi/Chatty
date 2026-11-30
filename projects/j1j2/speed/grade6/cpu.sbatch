#!/bin/bash
#SBATCH --job-name=sp6_cpu
#SBATCH --partition=cip
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=0:25:00
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/cpu/cpu.log
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/cpu/cpu.err
set -u
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/speed/grade6; RUN=/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/cpu
echo "host $(hostname) job $SLURM_JOB_ID $(date '+%F %T')"; nvidia-smi -L 2>/dev/null
$PY $C/prof_grade.py $RUN; rc=$?; echo "exit $rc"; exit $rc
