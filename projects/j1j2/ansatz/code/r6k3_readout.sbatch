#!/bin/bash
#SBATCH --job-name=pf_k3rd
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
# K=3 round-6 CPU readout (copy of r6_readout.sbatch with r6k3_bare.py): K, Vm once; controls = theta_4 table e 1.2184484428720862e-05 and pp2_s1 theta_5 table e 8.331857874447715e-06 (rel 1e-8, abort);
# arm k3 (readout/arms.txt 'k3:th' | 'k3:pdb'): bare e of theta_6, r_6, augmented c scan, VERDICT line.  Sizing: R6 readout job 17698157 (2 controls + 2 arms) MaxRSS ~17 GB; here 2 controls + 1 arm = 17-25 solves ~ 1 h against 4 h; 96G = 5x.
set -uo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; O=/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r6k3/readout
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
mkdir -p $O; echo "START $(date -Is) $(hostname) job=${SLURM_JOB_ID}" > $O/verdict.txt
/usr/bin/env python3 $C/r6k3_bare.py $O >> $O/readout.log 2>> $O/readout.err; rc=$?
echo "END $(date -Is) readout_rc=$rc" >> $O/verdict.txt
exit $rc
