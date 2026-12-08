#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
# PADERBORN H100 VARIANT (express_hpcalot) of s3p_grade_template.sbatch: same code, same CLI, paths under /scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor.
# POOR-START STORED LOOP, 8x8 grades of B_0 = rb8_prod params_00100 (consts of r8x8_poor/consts/B0, seed 1): one chain per array task, ARM in P0 | X1 | X1F.
#   P0  = sgn(B_0)|B_0| (s3_grade kind P0);  X1 = signed round 1, mode K with B_0's consts, no floor (flip on);  X1F = sgn(B_0)|B_0||u_1| (kind E1, flip off).
# Chain j = array task j: seed 3101+j, X0_pair_j (same pairing in every arm), M 256, burn 30 + 260 blocks (P0 pilot: same length), two-swap f64, block-end walkers saved (OUT/<name>/walkers.npy).
# usage (tools/submit.sh RUN LAUNCHER --array=0-7 --export=ALL,ARM=P0 --job-name=s3p_$ARM --output=RUN/grade/$ARM/slurm-%A_%a.out): RUN = r8x8_poor.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
ARM=${ARM:-X1}; T=${SLURM_ARRAY_TASK_ID:?array task}; R=${R:-/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor}; I=$R/inputs; OUT=$R/grade/$ARM; NAME=${ARM}_$T; mkdir -p $OUT/$NAME
case $ARM in P0) KIND=P0;; X1) KIND=X1;; X1F) KIND=E1;; *) echo "bad ARM" > $OUT/$NAME/FAILED.txt; exit 3;; esac
B0=$I/params_00100.npz; BLOCKS=${BLOCKS:-260}; BURN=${BURN:-30}
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=${PY:-/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python}
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" > $OUT/$NAME/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/$NAME/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID task=$T arm=$ARM kind=$KIND seed=$((3101+T)) blocks=$BLOCKS burn=$BURN; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum s3_*.py grade_hl.py gfmc_b2.py gfmc_aug8.py s1_8x8_lib.py pp2_lemma.py); sha256sum $B0 $I/consts.json $I/X0_pair_$T.npy; } >> $OUT/$NAME/run_metadata.txt
cd $R/code; $PY s3_grade.py $OUT/$NAME --kind $KIND --params $B0 --consts $I/consts.json --X0 $I/X0_pair_$T.npy --M 256 --blocks $BLOCKS --burn $BURN --seed $((3101+T)) --maxsec ${MAXSEC:-1e18} > $OUT/$NAME/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=$NAME rc=$rc gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h 'COST stage grade' $OUT/$NAME/progress.txt | tail -1 | cut -c1-200)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME/run_metadata.txt 2>/dev/null
exit $rc
