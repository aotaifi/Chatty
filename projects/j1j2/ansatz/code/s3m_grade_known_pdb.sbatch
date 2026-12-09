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
#SBATCH --time=01:00:00
# Known case of the bad-sign grades (s3m_grade_known_cmp.py): on ONE device, chain 0 (seed 3101, X0_pair_0), burn 30 + 10 blocks, M 256, of kind P0, kind M0 --msign B (must equal P0 bit for bit) and kind M0 Marshall (broken: must differ),
# then compared to the stored r8x8_poor P0 grade chain 0 (copied to G/known/stored_P0_0).  B_0's consts (inputs/consts_B0.json, w of B_0) for the P0 and msign-B runs; Marshall M0 with the M0 consts.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
G=${G:-/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor/m0g}; I=$G/inputs; O=$G/known; mkdir -p $O; B0=$I/params_00100.npz
export GFMC_M1_CODE=$G/code/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts_B0.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=${PY:-/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python}
{ hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; date -Is; (cd $G/code; sha256sum s3_*.py gfmc_b2.py grade_hl.py); } > $O/run_metadata.txt
cd $G/code; rc=0
run() { $PY s3_grade.py $O/$1 --kind $2 $3 --params $B0 --consts $4 --X0 $I/X0_pair_0.npy --M 256 --blocks 10 --burn 30 --seed 3101 > $O/$1.log 2>&1 || rc=$?; grep -h 'COST stage grade' $O/$1/progress.txt | tail -1 | cut -c1-160 >> $O/run_metadata.txt; }
run P0 P0 "" $I/consts_B0.json; run M0B M0 "--msign B" $I/consts_B0.json; run M0M M0 "" $I/consts.json
$PY $G/code/s3m_grade_known_cmp.py $O $O/stored_P0_0 > $O/known_cmp.log 2>&1; r2=$?
echo "$(date -Is) KNOWN_GRADE_DONE rc_runs=$rc rc_cmp=$r2 $(tail -1 $O/known_cmp.log)" >> $O/known_done.txt
exit $r2
