#!/bin/bash
#SBATCH --job-name=pf_m5prd
#SBATCH --partition=cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
# M5' CPU readout (copy of r6_readout.sbatch with m5p_read.py).  usage: m5p_read.sbatch OUTDIR MODE [PHASE]   (MODE rel|final|selftest; rel: ~2 exact solves + K,Vm build; final: 1 control + e_rel + e_end + 5-8 scan solves)
# Sizing: MaxRSS 17.2 GB (r5 readout 17672082, 8 cpu, same K/Vm); 96G = 5.6x.  Time: r5 readout ~2 min/solve incl. build -> rel ~0.3 h, final 0.5-0.8 h against 04:00 wall.
set -uo pipefail
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; O=$1; MODE=$2; PH=${3:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
mkdir -p $O; echo "START $(date -Is) $(hostname) job=${SLURM_JOB_ID} mode=$MODE phase=$PH" >> $O/verdict.txt
/usr/bin/env python3 $C/m5p_read.py $O $MODE $PH >> $O/readout.log 2>> $O/readout.err; rc=$?
echo "END $(date -Is) readout_rc=$rc" >> $O/verdict.txt
exit $rc
