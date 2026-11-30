#!/bin/bash
# rundir=/project/theorie/a/A.Otaifi/runs/j1j2/speed/a40_audit/full
#SBATCH --job-name=a40aud_full
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/speed/a40_audit/full/slurm-%j.out
#SBATCH --error=/project/theorie/a/A.Otaifi/runs/j1j2/speed/a40_audit/full/slurm-%j.err
bash /project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/a40_audit_run.sh /project/theorie/a/A.Otaifi/runs/j1j2/speed/a40_audit/full
