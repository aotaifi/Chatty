#!/bin/bash
# 10x10 P0 pilot (docs/designs/2026-12-07_poor_start_stored_loop.md '10x10' step 2; 2026-12-04 design 'Pilot'): guide P0 = sgn(B_0)|B_0| (sign from B_0's own w in
# inputs/consts_B0.json, the vmc_moments output of r10_consts), B_0 = rbL10_prod params_04150.  4 chains j = 0..3: seed 3101+j, X0_pair_j (1024 walkers drawn from |B_0|^2 by
# make_x0_L10.py, made here if absent), M 1024, dtau 0.1, burn 20 + 80 post-burn blocks, walkers saved after every block (Xblocks.npz, one file per chain).
# Then known case 2 (gradeL_known.py) on 1000 of the chains' last-block walker configurations.  Called by r10_pilot_{pdb,lmu}.sbatch with R, PY, MAXSEC set.
set -uo pipefail
: ${R:?R}; : ${PY:?PY}; : ${MAXSEC:?MAXSEC}
I=$R/inputs; OUT=$R/pilot/out; mkdir -p $OUT
if [ ! -f $I/consts_B0.json ] && grep -q "rc=0" $R/consts/consts_done.txt 2>/dev/null && [ -f $R/consts/consts.json ]; then   # submitted afterok on the constants job (lead 12-08): take its consts.json (w for the P0 sign) before its gate is read
  cp $R/consts/consts.json $I/consts_B0.json; echo "$(date -Is) PROGRESS consts_B0.json taken from $R/consts/consts.json (gate not yet read): $(cat $I/consts_B0.json | tr -d '\n ')" >> $OUT/progress.txt
fi
[ -f $I/consts_B0.json ] || { echo "no $I/consts_B0.json (the constants job has not passed its gate)" > $OUT/FAILED.txt; echo "PILOT_DONE job=${SLURM_JOB_ID:-none} rc=3 no consts" >> $OUT/pilot_done.txt; exit 3; }
export GFMC_M1_CODE=$R/code/m1 GK_P10=$I/params_04150.npz GK_RBLIB=$R/code/m1
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
cd $R/code
if [ ! -f $I/X0_pair_3.npy ]; then
  echo "$(date -Is) PROGRESS x0 start" >> $OUT/progress.txt
  $PY make_x0_L10.py $I $I/params_04150.npz --n 1024 --pairs 4 --therm 300 --seed 20261208 > $OUT/x0.log 2>&1 || { echo "PILOT_DONE job=${SLURM_JOB_ID:-none} rc=4 x0 failed" >> $OUT/pilot_done.txt; exit 4; }
  cp $I/x0_info.json $OUT/x0_info.json
fi
{ echo job=${SLURM_JOB_ID:-none}; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; sha256sum *.py m1/*.py; sha256sum $I/*; } > $OUT/run_metadata.txt
rcs=""
for j in 0 1 2 3; do
  echo "$(date -Is) PROGRESS chain P0_$j start" >> $OUT/progress.txt
  $PY gradeL.py $OUT/P0_$j --mode P0 --params $I/params_04150.npz --params_sha efa87657 --consts $I/consts_B0.json --M 1024 --dtau 0.1 --burn 20 --blocks 80 \
     --seed $((3101 + j)) --X0 $I/X0_pair_$j.npy --wchunk 256 --save_X 1 --maxsec $MAXSEC > $OUT/P0_$j.log 2>&1; rcs="$rcs P0_$j=$?"
done
echo "$(date -Is) PROGRESS known case 2 on walkers start" >> $OUT/progress.txt
GK_X10=$OUT/P0_0/Xblocks.npz,$OUT/P0_1/Xblocks.npz,$OUT/P0_2/Xblocks.npz,$OUT/P0_3/Xblocks.npz GK_X10_ALL=1 timeout 900 $PY gradeL_known.py $OUT/known_w --cases 2 --n10 1000 > $OUT/known_w.log 2>&1; rk=$?
echo "PILOT_DONE job=${SLURM_JOB_ID:-none}$rcs known_w=$rk $(date -Is)" >> $OUT/pilot_done.txt
sacct -j ${SLURM_JOB_ID:-0} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit 0
