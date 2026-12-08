#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --qos=nhr_low_gpu_a40
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=06:00:00
# SYMMETRIC run (12-08): params = the best BC arm of the winner, chosen by pp8_pick.py, which also applies the FN-lead pass line (missed -> exit 5, nothing run).
# PADERBORN A40 variant of pp8_rates.sbatch (same stages, same CLI): params = $P/train_pdb/params_final.npz; code = $P/rates_code (copy of the theorie working tree
# ansatz/code/*.py, r8x8_poor/code/m1, experiments/gfmc_fn_lattice/vmc_moments.py, experiments/rbmpp_6x6/rbmpp_lib.py); X0 = $P/rates/X0_pair_0.npy (copy of r8x8_poor inputs).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
P=${P:-/scratch/hpc-prf-ppdmrg/hpcalot/pp8_pure/sym}; O=$P/rates; mkdir -p $O
PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; C=$P/rates_code/ansatz; E=$P/rates_code/experiments/gfmc_fn_lattice
echo "$P/train_pdb job $SLURM_JOB_ID" > $P/WINNER.txt
PA=$($PY $P/code/pp8_pick.py $P 2>>$O/rates.txt); rc=$?; [ $rc = 0 ] && [ -f "$PA" ] || { echo "$(date -Is) RATES_NOT_RUN pick rc=$rc (passline missed or arm missing)" >> $O/rates.txt; exit 5; }
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export GFMC_M1_CODE=$P/rates_code/m1 G8_PROD8=$PA G8_PROD8_SHA=$(sha256sum $PA | cut -d' ' -f1) G8_CONSTS=$O/consts/consts.json
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; sha256sum $PA $C/s3_grade.py $C/s3_lib.py $C/s3_targets.py $C/pp2_lemma.py $E/vmc_moments.py; } >> $O/run_metadata.txt
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $O/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $O/run_metadata.txt; exit 3; }
t0=$(date +%s); $PY $E/vmc_moments.py $O/consts --params $PA --L 8 --proj none --chains 1024 --sweeps 80 --seeds 1,2 --chunk 256 > $O/consts.log 2>&1 || exit 4
echo "$(date -Is) COST stage consts wall_s $(( $(date +%s) - t0 ))" >> $O/rates.txt
for K in P0 X1; do $PY $C/s3_grade.py $O/grade_$K --kind $K --params $PA --consts $O/consts/consts.json --X0 $O/X0_pair_0.npy --M 256 --blocks 10 --burn 0 --seed 11 > $O/grade_$K.log 2>&1; grep -h "COST stage grade" $O/grade_$K/progress.txt >> $O/rates.txt; done
$PY $C/s3_targets.py $O/targets --params $PA --consts $O/consts/consts.json --pool $O/pool2048 --recheck 20 > $O/targets.log 2>&1; grep -h "COST stage targets" $O/targets.log >> $O/rates.txt
echo "$(date -Is) RATES_DONE" >> $O/rates.txt
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P >> $O/run_metadata.txt 2>/dev/null
