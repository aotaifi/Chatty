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
#SBATCH --time=4-00:00:00
# symK_8x8 PRODUCTION: PK = K params (0520c5be) with the full point-group projection (s3_grade --kind X1 --proj full, 1024 images), K-baseline consts (alpha -0.1754318715, E -31.915135844),
# array task j = chain PK_j: seed 3101+j, X0_pair_j, M 256, dtau 0.1, burn 30 + 256 post-burn blocks, two-swap f64 dedup tswc 32 audit 2 tol 1e-11 (the known-case setup, job 4768863).
# Expected 286 x 547 s = 43.5 h per chain on an A40 (measured, unit T); time 4 d, maxsec 300000 s (83 h) so a slow card stops cleanly with E_mix.npy written.
# usage (on Paderborn): cd $ROOT && sbatch --parsable --array=0-2 --job-name=symk_PK --output=$ROOT/prod/slurm/pdb-%A_%a.out code/symk_prod_pdb_a40.sbatch
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/scratch/hpc-prf-ppdmrg/hpcalot/symK_8x8; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
T=${SLURM_ARRAY_TASK_ID:?}; I=$R/inputs; CODE=$R/code; OUT=$R/prod; NAME=PK_$T; mkdir -p $OUT/$NAME
P=$I/K_params_final.npz; C=$I/K_consts_Kbase.json
export GFMC_M1_CODE=$CODE/m1 G8_PROD8=$P G8_CONSTS=$C
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" > $OUT/$NAME/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/$NAME/run_metadata.txt; exit 3; }
{ echo job=$SLURM_JOB_ID task=$T seed=$((3101+T)) blocks=256 burn=30; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $CODE; sha256sum *.py m1/*.py); sha256sum $P $C $I/X0_pair_$T.npy; } >> $OUT/$NAME/run_metadata.txt
cd $CODE; $PY s3_grade.py $OUT/$NAME --kind X1 --proj full --params $P --consts $C --X0 $I/X0_pair_$T.npy --M 256 --blocks 256 --burn 30 --seed $((3101+T)) --maxsec 300000 --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 > $OUT/$NAME/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE name=$NAME rc=$rc gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) $(grep -h 'COST stage grade' $OUT/$NAME/progress.txt | tail -1 | cut -c1-200)" >> $OUT/grade_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/$NAME/run_metadata.txt 2>/dev/null
exit $rc
