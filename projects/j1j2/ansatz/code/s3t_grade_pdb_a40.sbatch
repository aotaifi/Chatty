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
# PADERBORN gpu_a40 VARIANT of s3t_grade.sbatch (paths under /scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor; output T1/pdb/T1_<j>, rsynced back by the watcher).
# T1 GRADE: stored copy of round 1 (8x8 poor start) by fixed-node GFMC.  guide psi = Re[w B_0] (1 + d_net), B_0 = rb8_prod params_00100, d_net = fit_r1/out/theta_best.npy (RatNet8 lse_lin, S1Copy/NetD),
#   s3_grade --kind T with grade/T1/consts_alpha0.json (= inputs/consts.json with alpha 0: TGuide mode K at alpha 0 = P0; s3_grade has no --alpha).  Protocol of grade/P0 and grade/X1_a40: chain j = array task j:
#   seed 3101+j, X0_pair_j, M 256, dtau 0.1, burn 30 + 260 blocks, two-swap f64, walkers saved.  Output grade/T1/lmu/T1_<j>.  Code: frozen grade code r8x8_poor/code (same shas as the P0 / X1 grades).
# usage: sbatch --array=0-7 --export=ALL,ARM=T1,MAXSEC=24000 --job-name=s3t_T1_pdb --output=$R0/T1/pdb/slurm-%A_%a.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
ARM=${ARM:-T1}; T=${SLURM_ARRAY_TASK_ID:?array task}; R0=${R0:-/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor}; R=$R0/$ARM; I=$R0/inputs; OUT=$R/pdb; NAME=${ARM}_$T; mkdir -p $OUT/$NAME
B0=$I/params_00100.npz; C0=$R/consts_alpha0.json; TH=$R/theta_best.npy; BLOCKS=${BLOCKS:-260}; BURN=${BURN:-30}
export GFMC_M1_CODE=$R0/code/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R0/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=${PY:-/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python}
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" > $OUT/$NAME/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/$NAME/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID task=$T arm=$ARM kind=T seed=$((3101+T)) blocks=$BLOCKS burn=$BURN; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R0/code; sha256sum s3_*.py grade_hl.py gfmc_b2.py gfmc_aug8.py s1_8x8_lib.py pp2_lemma.py); sha256sum $B0 $C0 $TH $I/X0_pair_$T.npy; } >> $OUT/$NAME/run_metadata.txt
cd $R0/code; $PY s3_grade.py $OUT/$NAME --kind T --params $B0 --consts $C0 --thetas $TH --X0 $I/X0_pair_$T.npy --M 256 --blocks $BLOCKS --burn $BURN --seed $((3101+T)) --maxsec ${MAXSEC:-1e18} > $OUT/$NAME/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=$NAME rc=$rc gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h 'COST stage grade' $OUT/$NAME/progress.txt | tail -1 | cut -c1-200)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME/run_metadata.txt 2>/dev/null
exit $rc
