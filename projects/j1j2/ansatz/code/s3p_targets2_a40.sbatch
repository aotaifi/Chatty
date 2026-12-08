#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:a40:1
#SBATCH --qos=nhr_low_gpu_a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=08:00:00
#SBATCH --job-name=s3p_t2a40
# PADERBORN A40 (nhr_low_gpu_a40) ROW-SPLIT COPY of s3p_targets2_pdb.sbatch (array 0-7, task i = rows [i*PART, min(n,(i+1)*PART)) of the 450,185, PART 56320 = 220 chunks of 256, so every chunk is the unsplit chunk; merge: s3p_targets2_merge.py). POOR-START STORED LOOP round-2 target pass: E_L[psi_1], psi_1 = X1 (signed round 1, mode K on B_0 = rb8_prod params_00100 with r8x8_poor/inputs/consts.json, no d network),
# on the 450,185 rows of inputs/sub450k.npz (idx into pool/rows.npz words).  s3_targets.py UNCHANGED, --sign lanczos (default), audit_tol 1e-5 (default), every column kept: EL, lnpsi_rel, sgn_rel, f1, T, lnBre, nanti (+ summary.json, meta.json, chunk_audit.npy).
# The round-2 neighbour-sum sign (STORAGE AMENDMENT 6) is applied later from these columns (diag from the words; sgn_psi = sgn_rel sgn(B_0)); no --consts_k here (alpha_2, E_2 are not fixed yet).
# Tree $R (Paderborn): code_t2/ (worktree ansatz/code files + m1/, sha256 in code_t2/CODE_SHA256.txt), targets2/in (consts.json, sub450k.npz, rows.npz = pool rows with the Born weights W), targets2/pool/words.npy, targets2/out (results).
# Wall: MAXSEC kills only s3_targets (SIGTERM; resumable from progress.json, up to 5120 rows redone); a second submission of this same launcher resumes.  After 'S3_TARGETS DONE' the 1024-row one-swap recheck runs (s3p_targets2_recheck.py).
# usage: tools/submit.sh-like, on login4: sbatch --output=$R/targets2/out/slurm-%j.out s3p_targets2_pdb.sbatch   (R, MAXSEC overridable by --export=ALL,...)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=${R:-/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor}; T=$R/targets2; I=$T/in; TA=$R/targets2_a40; I0=${SLURM_ARRAY_TASK_ID:?array task}; PART=${PART:-56320}; NTOT=450185; RS=$((I0*PART)); RE=$(((I0+1)*PART)); [ $RE -ge $NTOT ] && RE=$NTOT; OUT=$TA/part_$I0; CODE=$R/code_t2a40; mkdir -p $OUT
MAXSEC=${MAXSEC:-24000}; B0=$R/inputs/params_00100.npz
PY=${PY:-/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python}
fail() { echo "$(date -Is) PREFLIGHT_FAIL $1" | tee -a $OUT/FAILED.txt; exit 4; }
# inputs and code must be the verified copies (md5 of the local files in r8x8_poor/{inputs,pool,targets2/pool}; sha256 of the worktree code)
chk() { [ "$(md5sum $1 | cut -d' ' -f1)" = "$2" ] || fail "md5 $1 != $2"; }
chk $I/consts.json 410ac886a14c118c8436e909730f7e18; chk $I/sub450k.npz d82dcc75736d600ebaf9182bfdfa6cd9; chk $I/rows.npz 4dbd352814806a26e6f550ea8886f92f; chk $T/pool/words.npy f56ddc69bcb0aa4d95863a6f03820f86
[ "$(sha256sum $B0 | cut -c1-12)" = "aec38e374814" ] || fail "params sha256 $B0"
(cd $CODE && sha256sum -c CODE_SHA256.txt --quiet) || fail "code sha256 != worktree CODE_SHA256.txt"
export GFMC_M1_CODE=$CODE/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json S1_PROD8=$B0 S1_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0 PYTHONUNBUFFERED=1
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $OUT/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID task=$I0 rows=$RS:$RE maxsec=$MAXSEC; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; cat $CODE/CODE_SHA256.txt; sha256sum $B0; md5sum $I/* $T/pool/words.npy; } >> $OUT/run_metadata.txt
cd $CODE
timeout -k 60 $MAXSEC $PY s3_targets.py $OUT --consts $I/consts.json --params $B0 --pool $T/pool --subsample $I/sub450k.npz --weights $I/rows.npz --row_start $RS --row_end $RE >> $OUT/targets.log 2>&1; rc=$?
echo "$(date -Is) TARGETS_PASS_END part=$I0 rc=$rc (124 = MAXSEC, resumable) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h 'COST stage targets' $OUT/targets.log | tail -1 | cut -c1-200)" >> $TA/targets2_done.txt
if [ $rc = 0 ] && grep -q 'S3_TARGETS DONE' $OUT/targets.log; then
  timeout -k 60 1200 $PY s3p_targets2_recheck.py $OUT --pool $T/pool --subsample $I/sub450k.npz --params $B0 --consts $I/consts.json --n 128 --row_start $RS --row_end $RE >> $OUT/recheck.log 2>&1; rc2=$?
  echo "$(date -Is) RECHECK_END part=$I0 rc=$rc2 $(grep -h 'S3P_TARGETS2_RECHECK DONE' $OUT/recheck.log | tail -1 | cut -c1-200)" >> $TA/targets2_done.txt; [ $rc2 = 0 ] || rc=$rc2
fi
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
