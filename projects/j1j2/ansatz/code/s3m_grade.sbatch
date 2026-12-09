#!/bin/bash
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --time=07:00:00
# BAD-SIGN START grades at 8x8 (docs/designs/2026-12-08_bad_sign_start_8x8.md step 2), theorie copy ("lmu") of a race pair: one chain per array task, ARM in P0M | X1M.
#   P0M = M_0 = Marshall x |B_0| (s3_grade kind M0);  X1M = M_0 u_1^M signed (kind MK, alpha_1^M and E^M from inputs/consts.json = r8x8_poor/m0/consts/consts.json).
# Chain j = array task j: seed 3101+j, X0_pair_j (the r8x8_poor files: |M_0|^2 = |B_0|^2, so the same Born draws), M 256, burn 30 + 260 blocks, two-swap f64.  Output G/ARM/lmu/ARM_j.
# Race rule (watcher s3m_grade_watch.sh): the first copy to START cancels its still-pending twin; the first to FINISH is used and the running twin is cancelled.  A task that finds winner_<j>.txt naming the other copy exits at once.
# usage: tools/submit.sh G/ARM s3m_grade.sbatch --array=0-7 --export=ALL,ARM=ARM,MAXSEC=24000 --job-name=s3m_ARM --output=G/ARM/slurm-%A_%a.out   (G = r8x8_poor/m0/grade)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
ARM=${ARM:?ARM}; T=${SLURM_ARRAY_TASK_ID:?array task}; G=${G:-/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/m0/grade}; I=$G/inputs; OUT=$G/$ARM/lmu; NAME=${ARM}_$T; COPY=lmu
if [ -f $G/$ARM/winner_$T.txt ] && ! grep -q "copy=$COPY" $G/$ARM/winner_$T.txt; then echo "twin already won chain $T: $(cat $G/$ARM/winner_$T.txt)"; exit 0; fi
mkdir -p $OUT/$NAME
case $ARM in P0M) KIND=M0;; X1M) KIND=MK;; *) echo "bad ARM" > $OUT/$NAME/FAILED.txt; exit 3;; esac
B0=/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz; BLOCKS=${BLOCKS:-260}; BURN=${BURN:-30}
export GFMC_M1_CODE=$G/code/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=${PY:-/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python}
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" > $OUT/$NAME/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/$NAME/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID task=$T arm=$ARM copy=$COPY kind=$KIND seed=$((3101+T)) blocks=$BLOCKS burn=$BURN; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $G/code; sha256sum s3_*.py grade_hl.py gfmc_b2.py gfmc_aug8.py s1_8x8_lib.py pp2_lemma.py); sha256sum $B0 $I/consts.json $I/X0_pair_$T.npy; } >> $OUT/$NAME/run_metadata.txt
date +%s > $OUT/$NAME/START_EPOCH
cd $G/code; $PY s3_grade.py $OUT/$NAME --kind $KIND --params $B0 --consts $I/consts.json --X0 $I/X0_pair_$T.npy --M 256 --blocks $BLOCKS --burn $BURN --seed $((3101+T)) --maxsec ${MAXSEC:-1e18} > $OUT/$NAME/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=$NAME copy=$COPY rc=$rc gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h 'COST stage grade' $OUT/$NAME/progress.txt | tail -1 | cut -c1-200)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME/run_metadata.txt 2>/dev/null
exit $rc
