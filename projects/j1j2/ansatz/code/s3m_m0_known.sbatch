#!/bin/bash
#SBATCH --partition=cip-ws,th-ws,small
#SBATCH --constraint=x86-64-v3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=10G
#SBATCH --no-requeue
#SBATCH --time=10:00:00
#SBATCH --job-name=s3m_known
# Step 0 of docs/designs/2026-12-08_bad_sign_start_8x8.md: (1) regression dump of modes P0/K/E1 with the PRE-EDIT code tree (OLDCODE) and the edited tree (CODE), compared to exactly 0;
# (2) known cases a (1000 rows), b, c of modes M0/MK (s3m_m0_known.py).  Usage: sbatch --chdir OUTDIR [--array=0-2] s3m_m0_known.sbatch  (env OLDCODE, CODE_RUN, OUTDIR; SKIP_DUMP=1 skips (1)).
# Array task 0/1/2 = case a/b/c alone (known_<case>/known.json); no array = all cases in one task.  First run 18541554 (one task, 3 h wall): the 200-row dumps alone took ~1.5 h each on th-ws (JIT compiles
# per guide instance dominate on CPU), so 10 h wall and a persistent JAX compile cache here.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
source /scratch/a/A.Otaifi/ansatz_runs/pfaffian_v/cpu/env.sh
CODE=${CODE_RUN:?CODE_RUN}; OLDCODE=${OLDCODE:?OLDCODE}; O=${OUTDIR:?OUTDIR}; mkdir -p $O
export JAX_COMPILATION_CACHE_DIR=/scratch/a/A.Otaifi/j1j2_runs/r8x8_poor/m0_jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1 PYTHONPATH= OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" G8_ALLOW_CPU=1 JAX_DEFAULT_MATMUL_PRECISION=highest PYTHONUNBUFFERED=1
{ hostname; date -Is; sha256sum $CODE/gfmc_b2.py $CODE/s3_lib.py $OLDCODE/gfmc_b2.py $OLDCODE/s3_lib.py; } > $O/run_metadata.txt
cd $O
if [ -z "${SKIP_DUMP:-}" ]; then
$PY $CODE/s3m_mode_dump.py $OLDCODE $O/dump_old.npz --n 200 > $O/dump_old.log 2>&1; r1=$?
$PY $CODE/s3m_mode_dump.py $CODE $O/dump_new.npz --n 200 > $O/dump_new.log 2>&1; r2=$?
$PY $CODE/s3m_mode_dump.py --compare $O/dump_old.npz $O/dump_new.npz > $O/dump_compare.log 2>&1; r3=$?
echo "$(date -Is) DUMP rc $r1 $r2 compare $r3 $(tail -1 $O/dump_compare.log)" >> $O/known_done.txt
fi
case "${SLURM_ARRAY_TASK_ID:-}" in 0) K=a; SK=b,c;; 1) K=b; SK=a,c;; 2) K=c; SK=a,b;; *) K=all; SK=;; esac
GFMC_M1_CODE=$CODE/m1 $PY $CODE/s3m_m0_known.py $O/known_$K --n 1000 --nb 4000 ${SK:+--skip $SK} > $O/known_$K.log 2>&1; r4=$?
echo "$(date -Is) KNOWN case $K rc $r4 $(tail -1 $O/known_$K.log)" >> $O/known_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $O/run_metadata.txt 2>/dev/null
