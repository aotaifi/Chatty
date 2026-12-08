#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --time=06:00:00
# SYMMETRIC run (12-08): params = the best BC arm of the winner, chosen by pp8_pick.py, which also applies the FN-lead pass line (missed -> exit 5, nothing run).
# RATES of the pure pair product 8x8 (PI task 2026-12-08 18:06, step 3), run AFTER the training (params = the winner's params_final.npz, from RUN/WINNER.txt):
#  (1) consts json (alpha_1, E_1, w) of the state: vmc_moments.py --proj none, 1024 chains, 80 sweeps, seeds 1,2 (as r8x8_poor consts/B0);
#  (2) s3_grade kind P0 and kind X1: 10 blocks each, M 256, burn 0, X0 = r8x8_poor inputs/X0_pair_0.npy (rate only; not an energy);
#  (3) s3_targets (round-1 E_L pass of X1's base, no thetas) on 2048 pool rows (copy of the first 2048 rows of r8x8_poor targets2/pool/words.npy in RUN/rates/pool2048).
# DEV=cpu (env): JAX on CPU (G8_ALLOW_CPU=1), for the case the CPU training copy won.
# Every stage prints its COST line (s_per_block / s_per_1000_rows with the device). Components tested on CPU with a 20-step smoke state (vmc_moments, P0, X1: ok;
# s3_targets on proj 'none' NOT run before this job).  usage: tools/submit.sh RUN pp8_rates.sbatch -p cip --gres=gpu:a40-16gb:1 -c 4 --mem=24G --job-name=pp8_rates --output=RUN/rates/slurm-%j.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=${R:-/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sym}; O=$R/rates; mkdir -p $O
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code
E=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice; RP=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor
P=$($PY $R/code/pp8_pick.py $R 2>>$O/rates.txt); rc=$?; [ $rc = 0 ] && [ -f "$P" ] || { echo "$(date -Is) RATES_NOT_RUN pick rc=$rc (passline missed or arm missing)" >> $O/rates.txt; exit 5; }
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export GFMC_M1_CODE=$RP/code/m1 G8_PROD8=$P G8_PROD8_SHA=$(sha256sum $P | cut -d' ' -f1) G8_CONSTS=$O/consts/consts.json
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; sha256sum $P $C/s3_grade.py $C/s3_lib.py $C/s3_targets.py $C/pp2_lemma.py $E/vmc_moments.py; } >> $O/run_metadata.txt
if [ "${DEV:-gpu}" = cpu ]; then export JAX_PLATFORMS=cpu G8_ALLOW_CPU=1; lscpu | grep "Model name" >> $O/run_metadata.txt; else
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $O/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $O/run_metadata.txt; exit 3; }; fi
t0=$(date +%s); $PY $E/vmc_moments.py $O/consts --params $P --L 8 --proj none --chains 1024 --sweeps 80 --seeds 1,2 --chunk 256 > $O/consts.log 2>&1 || exit 4
echo "$(date -Is) COST stage consts wall_s $(( $(date +%s) - t0 ))" >> $O/rates.txt
for K in P0 X1; do $PY $C/s3_grade.py $O/grade_$K --kind $K --params $P --consts $O/consts/consts.json --X0 $RP/inputs/X0_pair_0.npy --M 256 --blocks 10 --burn 0 --seed 11 > $O/grade_$K.log 2>&1; grep -h "COST stage grade" $O/grade_$K/progress.txt >> $O/rates.txt; done
$PY $C/s3_targets.py $O/targets --params $P --consts $O/consts/consts.json --pool $O/pool2048 --recheck 20 > $O/targets.log 2>&1; grep -h "COST stage targets" $O/targets.log >> $O/rates.txt
echo "$(date -Is) RATES_DONE" >> $O/rates.txt
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,MaxRSS,State -P >> $O/run_metadata.txt 2>/dev/null
