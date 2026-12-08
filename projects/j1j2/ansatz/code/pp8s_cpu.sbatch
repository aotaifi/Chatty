#!/bin/bash
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --time=06:00:00
# pure-PP 8x8 stage A, theorie CPU copy (JAX on CPU, 4 cores): array task = unit (0 = P0 chains 0-7 + part B; 1-8 = X1 chain unit-1), code/pp8s_unit.sh.
# Rate (2026-12-08, workstation Xeon W-2245, 4 threads, 4 blocks): X1 17-20 s/block -> ~1.6 h per X1 chain against 6 h.
# usage: tools/submit.sh RUN code/pp8s_cpu.sbatch --array=0-8 --job-name=pp8s_cpu --output=RUN/copies/cpu/slurm-%A_%a.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export ROOT=/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA PLACE=cpu PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
export OUTC=$ROOT/copies/cpu JAXC=$ROOT/jaxcache_cpu UNIT_TEST_CPU=1 OMP_NUM_THREADS=4
mkdir -p $OUTC $JAXC
bash $ROOT/code/pp8s_unit.sh ${SLURM_ARRAY_TASK_ID:?array task}; rc=$?
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUTC/unit_${SLURM_ARRAY_TASK_ID}/run_metadata.txt 2>/dev/null
exit $rc
