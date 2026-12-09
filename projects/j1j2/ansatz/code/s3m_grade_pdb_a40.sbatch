#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_low_gpu_a40
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=07:00:00
# BAD-SIGN START grades at 8x8, Paderborn gpu_a40 copy ("pdb") of the race pair of s3m_grade.sbatch (same code and CLI; paths under /scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor/m0g; the watcher rsyncs the winning chain back to G/ARM/pdb/ARM_j).
# usage (on login4): sbatch --array=0-7 --export=ALL,ARM=P0M|X1M,MAXSEC=24000 --job-name=s3m_ARM_pdb s3m_grade_pdb_a40.sbatch   (--dependency=afterok:<known-case job> for production)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
ARM=${ARM:?ARM}; T=${SLURM_ARRAY_TASK_ID:?array task}; G=${G:-/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor/m0g}; I=$G/inputs; OUT=$G/$ARM/pdb; NAME=${ARM}_$T; COPY=pdb
if [ -f $G/$ARM/winner_$T.txt ] && ! grep -q "copy=$COPY" $G/$ARM/winner_$T.txt; then echo "twin already won chain $T: $(cat $G/$ARM/winner_$T.txt)"; exit 0; fi
mkdir -p $OUT/$NAME
case $ARM in P0M) KIND=M0;; X1M) KIND=MK;; *) echo "bad ARM" > $OUT/$NAME/FAILED.txt; exit 3;; esac
B0=$I/params_00100.npz; BLOCKS=${BLOCKS:-260}; BURN=${BURN:-30}
export GFMC_M1_CODE=$G/code/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=${PY:-/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python}
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" > $OUT/$NAME/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/$NAME/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID task=$T arm=$ARM copy=$COPY kind=$KIND seed=$((3101+T)) blocks=$BLOCKS burn=$BURN; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $G/code; sha256sum s3_*.py grade_hl.py gfmc_b2.py gfmc_aug8.py s1_8x8_lib.py pp2_lemma.py); sha256sum $B0 $I/consts.json $I/X0_pair_$T.npy; } >> $OUT/$NAME/run_metadata.txt
date +%s > $OUT/$NAME/START_EPOCH
cd $G/code; $PY s3_grade.py $OUT/$NAME --kind $KIND --params $B0 --consts $I/consts.json --X0 $I/X0_pair_$T.npy --M 256 --blocks $BLOCKS --burn $BURN --seed $((3101+T)) --maxsec ${MAXSEC:-1e18} > $OUT/$NAME/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=$NAME copy=$COPY rc=$rc gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h 'COST stage grade' $OUT/$NAME/progress.txt | tail -1 | cut -c1-200)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME/run_metadata.txt 2>/dev/null
exit $rc
