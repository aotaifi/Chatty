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
#SBATCH --time=01:30:00
# PADERBORN gpu_a40 VARIANT of s3t_known.sbatch (paths under /scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor; submitted by ssh, results rsynced back to grade/T1/known).
# T1 GRADE KNOWN CASES (stored copy of round 1, 8x8 poor start).  Chain 0, 10 blocks each, same protocol as grade/P0 (seed 3101, X0_pair_0, M 256, dtau 0.1, twoswap f64), frozen grade code r8x8_poor/code (s3_grade faa06cf0, s3_lib 471f255b).
#  a    : --kind T, NO thetas, consts_alpha0.json (alpha 0)  -> must equal grade/P0/P0_0 E_mix_all[:10] (same seed).
#  a_x1 : --kind T, NO thetas, consts.json (alpha_1)          -> equals the X1 grade (grade/X1_a40/X1_0 E_mix_all[:10]): shows T at the stock consts is X1 x (1+d), the round-2 form, NOT the stored copy of round 1.
#  bc   : s3t_known.py (broken thetas on 100 rows; NetD vs the fit's d_all).
# usage: tools/submit.sh RUN launch/s3t_known.sbatch  (RUN = runs/j1j2/r8x8_poor/grade/T1; output RUN/known)
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R0=/scratch/hpc-prf-ppdmrg/hpcalot/r8x8_poor; R=$R0/T1; OUT=$R/known; I=$R0/inputs; mkdir -p $OUT
B0=$I/params_00100.npz; C0=$R/consts_alpha0.json; TH=$R/theta_best.npy
export GFMC_M1_CODE=$R0/code/m1 G8_PROD8=$B0 G8_CONSTS=$I/consts.json
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R0/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
PY=${PY:-/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python}
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; $PY -c "import jax; print(jax.devices())"; (cd $R0/code; sha256sum s3_grade.py s3_lib.py s1_8x8_lib.py grade_hl.py); sha256sum $B0 $C0 $TH; } > $OUT/run_metadata.txt 2>&1
cd $R0/code
for CASE in a a_x1; do
  if [ $CASE = a ]; then C=$C0; else C=$I/consts.json; fi
  $PY s3_grade.py $OUT/$CASE --kind T --params $B0 --consts $C --X0 $I/X0_pair_0.npy --M 256 --blocks 10 --burn 0 --seed 3101 > $OUT/${CASE}.log 2>&1; echo "$(date -Is) KNOWN_CASE $CASE rc=$? $(grep -h 'COST stage grade' $OUT/$CASE/progress.txt | tail -1 | cut -c1-220)" >> $OUT/known_done.txt
done
$PY $R/code/s3t_known.py $OUT/bc --code $R0/code --params $B0 --consts $C0 --theta $TH --walkers100 $R/known_in/walkers100.npy --crows $R/known_in/c_rows.npz > $OUT/bc.log 2>&1; echo "$(date -Is) KNOWN_CASE bc rc=$? $(tail -1 $OUT/bc.log)" >> $OUT/known_done.txt
