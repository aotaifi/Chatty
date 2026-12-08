#!/bin/bash
#SBATCH --partition=th-ws,small
#SBATCH --constraint=x86-64-v3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=10G
#SBATCH --no-requeue
#SBATCH --time=03:00:00
#SBATCH --job-name=s3p_t2cpuB
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/targets2_cpu/slurmB-%A_%a.out
# THEORIE-CPU THIRD COPY of the round-2 target pass E_L[psi_1] (same code_t2a40, args and inputs as s3p_targets2_a40.sbatch, G8_ALLOW_CPU=1, ONE thread per task: measured 2026-12-08, 512 rows, 1 thread 622 s/1000 rows
# (naples04, Zen1), 8 threads 431 (262h), 32 threads 469 (crick2): threads do not scale, 8 vs 32 threads bitwise identical; MaxRSS 5.1 GB at 1 thread).
# BATCH B (2026-12-08 16:20): array 0-114, task t = part id 30+t = rows [215040+t*2048, min(450185,215040+(t+1)*2048)) (2048 = 8 chunks of 256, all chunk-aligned; last part 448512:450185 = 1673 rows). Parts 0-29 (rows 0:215040, 7168 rows each) are batch A, job 18535839 (launcher s3p_targets2_cpu.sbatch). Merge: s3p_targets2_merge.py ... --nparts 145. Reason: the cluster partition caps us at 50 jobs (30 slots left) and has no idle cores; th-ws/small take the rest.
# per-part recheck 5 rows here (30 x 17 + 115 x 5 = 1085 >= 1024).  MAXSEC kills only s3_targets (resumable from progress.json); a second submission of this launcher with --array=<i> resumes.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor; I=$R/inputs; TA=$R/targets2_cpu; WORDS=$R/targets2/pool; ROWS=$R/pool/rows.npz; I0=${SLURM_ARRAY_TASK_ID:?array task}; PART=2048; NTOT=450185; BASE=215040; PID=$((30+I0))
RS=$((BASE+I0*PART)); RE=$((BASE+(I0+1)*PART)); [ $RE -ge $NTOT ] && RE=$NTOT; OUT=$TA/part_$PID; CODE=$R/targets2_a40/code_t2a40; mkdir -p $OUT
MAXSEC=${MAXSEC:-9000}; B0=/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz
source /scratch/a/A.Otaifi/ansatz_runs/pfaffian_v/cpu/env.sh; CODE=$R/targets2_a40/code_t2a40   # env.sh overwrites CODE (ansatz/code): reset it
export OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" G8_ALLOW_CPU=1 JAX_DEFAULT_MATMUL_PRECISION=highest PYTHONUNBUFFERED=1
fail() { echo "$(date -Is) PREFLIGHT_FAIL $1" | tee -a $OUT/FAILED.txt; exit 4; }
chk() { [ "$(md5sum $1 | cut -d' ' -f1)" = "$2" ] || fail "md5 $1 != $2"; }
chk $I/consts.json 410ac886a14c118c8436e909730f7e18; chk $I/sub450k.npz d82dcc75736d600ebaf9182bfdfa6cd9; chk $ROWS 4dbd352814806a26e6f550ea8886f92f; chk $WORDS/words.npy f56ddc69bcb0aa4d95863a6f03820f86
[ "$(sha256sum $B0 | cut -c1-12)" = "aec38e374814" ] || fail "params sha256 $B0"
(cd $CODE && sha256sum -c CODE_SHA256.txt --quiet) || fail "code sha256 != CODE_SHA256.txt"
export GFMC_M1_CODE=$CODE/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json S1_PROD8=$B0 S1_CONSTS=$I/consts.json
{ echo job=$SLURM_JOB_ID task=$I0 part=$PID rows=$RS:$RE maxsec=$MAXSEC; hostname; date -Is; cat $CODE/CODE_SHA256.txt; sha256sum $B0; } >> $OUT/run_metadata.txt
cd $CODE
timeout -k 60 $MAXSEC $PY s3_targets.py $OUT --consts $I/consts.json --params $B0 --pool $WORDS --subsample $I/sub450k.npz --weights $ROWS --row_start $RS --row_end $RE --log_every 2 >> $OUT/targets.log 2>&1; rc=$?
echo "$(date -Is) TARGETS_PASS_END part=$PID rc=$rc (124 = MAXSEC, resumable) $(hostname) $(grep -h 'COST stage targets' $OUT/targets.log | tail -1 | cut -c1-200)" >> $TA/targets2_done.txt
if [ $rc = 0 ] && grep -q 'S3_TARGETS DONE' $OUT/targets.log; then
  timeout -k 60 1200 $PY s3p_targets2_recheck.py $OUT --pool $WORDS --subsample $I/sub450k.npz --params $B0 --consts $I/consts.json --n 5 --row_start $RS --row_end $RE >> $OUT/recheck.log 2>&1; rc2=$?
  echo "$(date -Is) RECHECK_END part=$PID rc=$rc2 $(grep -h 'S3P_TARGETS2_RECHECK DONE' $OUT/recheck.log | tail -1 | cut -c1-200)" >> $TA/targets2_done.txt; [ $rc2 = 0 ] || rc=$rc2
fi
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
