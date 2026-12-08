#!/bin/bash
#SBATCH --partition=cip-ws,cip,inter,small
#SBATCH --constraint=x86-64-v3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=10G
#SBATCH --no-requeue
#SBATCH --time=10:00:00
#SBATCH --job-name=s3m_m0
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/m0/slurm-%A_%a.out
# E_L[M0] pass of the bad-sign start (docs/designs/2026-12-08_bad_sign_start_8x8.md step 1): s3_targets.py --guide M0 (M0 = Marshall x |B_0|, gfmc_b2 mode MK at alpha = 0, two-swap path,
# E_L[M0] at x and at every one-swap endpoint), rows of m0/inputs/rows_m0.npz (519,124 = union of inputs/sub450k.npz idx and all 449,920 beta = 1 Born rows of pool/rows.npz), one thread per task
# (as s3p_targets2_cpu2.sbatch).  array task t = part t = rows [t*PART, min(NTOT,(t+1)*PART)), PART multiple of 256.  Per-part recheck NRE rows against mode M0 (one-swap, x only).
# env overrides (known case / probe): ROWSIDX (rows npz, its md5 checked only for the default), NTOT, PART, PARTS (output base), DONEF, MSIGN (marshall | B), NRE, NBR (nbEL recheck rows per part).
# MAXSEC kills only s3_targets (resumable from progress.json); resubmitting this launcher with --array=<t> resumes.  Merge + consts: s3m_m0_consts.py (watcher chain_watch_m0.sh).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor; I=$R/inputs; RUN=$R/m0; WORDS=$R/targets2/pool; I0=${SLURM_ARRAY_TASK_ID:?array task}
ROWSIDX=${ROWSIDX:-$RUN/inputs/rows_m0.npz}; NTOT=${NTOT:-519124}; PART=${PART:?PART}; NRE=${NRE:-6}; NBR=${NBR:-2}; MSIGN=${MSIGN:-marshall}; PARTS=${PARTS:-$RUN/parts}; DONEF=${DONEF:-$RUN/m0_done.txt}
RS=$((I0*PART)); RE=$(((I0+1)*PART)); [ $RE -ge $NTOT ] && RE=$NTOT; OUT=$PARTS/part_$I0; mkdir -p $OUT
MAXSEC=${MAXSEC:-30600}; B0=/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz
source /scratch/a/A.Otaifi/ansatz_runs/pfaffian_v/cpu/env.sh; CODE=$RUN/code   # env.sh overwrites CODE: reset it
export OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" G8_ALLOW_CPU=1 JAX_DEFAULT_MATMUL_PRECISION=highest PYTHONUNBUFFERED=1
fail() { echo "$(date -Is) PREFLIGHT_FAIL $1" | tee -a $OUT/FAILED.txt; echo "$(date -Is) TARGETS_PASS_END part=$I0 rc=4 preflight" >> $DONEF; exit 4; }
chk() { [ "$(md5sum $1 | cut -d' ' -f1)" = "$2" ] || fail "md5 $1 != $2"; }
chk $I/consts.json 410ac886a14c118c8436e909730f7e18; [ $ROWSIDX = $RUN/inputs/rows_m0.npz ] && chk $ROWSIDX 0cc7c12b3d990efc5359d039e844cd15; chk $WORDS/words.npy f56ddc69bcb0aa4d95863a6f03820f86
[ "$(sha256sum $B0 | cut -c1-12)" = "aec38e374814" ] || fail "params sha256 $B0"
(cd $CODE && sha256sum -c CODE_SHA256.txt --quiet) || fail "code sha256 != CODE_SHA256.txt"
export GFMC_M1_CODE=$CODE/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json S1_PROD8=$B0 S1_CONSTS=$I/consts.json
{ echo job=$SLURM_JOB_ID task=$I0 rows=$RS:$RE maxsec=$MAXSEC msign=$MSIGN rowsidx=$ROWSIDX; hostname; date -Is; cat $CODE/CODE_SHA256.txt; sha256sum $B0; } >> $OUT/run_metadata.txt
cd $CODE
timeout -k 60 $MAXSEC $PY s3_targets.py $OUT --guide M0 --msign $MSIGN --consts $I/consts.json --params $B0 --pool $WORDS --subsample $ROWSIDX --row_start $RS --row_end $RE --log_every 2 >> $OUT/targets.log 2>&1; rc=$?
echo "$(date -Is) TARGETS_PASS_END part=$I0 rc=$rc (124 = MAXSEC, resumable) $(hostname) $(grep -h 'COST stage targets' $OUT/targets.log | tail -1 | cut -c1-200)" >> $DONEF
if [ $rc = 0 ] && grep -q 'S3_TARGETS DONE' $OUT/targets.log; then
  timeout -k 60 1200 $PY s3p_targets2_recheck.py $OUT --guide M0 --msign $MSIGN --nb_rows $NBR --pool $WORDS --subsample $ROWSIDX --params $B0 --consts $I/consts.json --n $NRE --row_start $RS --row_end $RE >> $OUT/recheck.log 2>&1; rc2=$?
  echo "$(date -Is) RECHECK_END part=$I0 rc=$rc2 $(grep -h 'S3P_TARGETS2_RECHECK DONE' $OUT/recheck.log | tail -1 | cut -c1-200)" >> $DONEF; [ $rc2 = 0 ] || rc=$rc2
fi
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
