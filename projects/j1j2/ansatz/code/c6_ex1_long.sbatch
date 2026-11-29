#!/bin/bash
#SBATCH --job-name=c6_ex1
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40:1
#SBATCH --nice=1000
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=128G
#SBATCH --time=1:30:00
#SBATCH --no-requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_ex1/logs/%x_%A_%a.log
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_ex1/logs/%x_%A_%a.err
# array task i = TASKS[i] of c6_ex1.py (0 known0, 1 known1, 2 broken, 3-5 full4, 6-15 c1-only). CPU code (scipy LOBPCG) as the chains' stage jobs; the GPU is placement only.
set -u
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN=/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_ex1; DAT=/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_ex1
CODE=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
T=$($PY -I -c "import sys,importlib.util as u;s=u.spec_from_file_location('c','$CODE/c6_ex1.py');m=u.module_from_spec(s);s.loader.exec_module(m);print(m.TASKS[$SLURM_ARRAY_TASK_ID])")
echo "host $(hostname) job $SLURM_JOB_ID task $T $(date '+%F %T')"; sha256sum $CODE/c6_ex1.py
$PY $CODE/c6_ex1.py $T $RUN $DAT; rc=$?; echo "c6_ex1 exit $rc"; exit $rc
