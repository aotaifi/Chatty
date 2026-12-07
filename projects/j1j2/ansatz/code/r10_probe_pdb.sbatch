#!/bin/bash
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --no-requeue
#SBATCH --time=00:30:00
# 10x10 CODE PROBE (step 1 of docs/designs/2026-12-07_poor_start_stored_loop.md '10x10'; no production): (a) gradeL_known.py cases 1-4 on the H100,
# (order: timing chains first, then the known cases under timeout 720 s)
# (b) ONE timing chain P0 (sgn|B_0|, B_0 = rbL10_prod params_04150) M 1024, 5 burn + 10 blocks from random Sz = 0 starts, walkers saved at the end,
# (c) ONE timing chain F (two-hop guide, delta 0.1, PLACEHOLDER constants alpha -0.17 E -49.7267 w 1: timing only) from P0's last walkers, 10 blocks,
#     production flags --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 --precision f64.  Staged by r10_probe_stage.sh.
# rundir=/scratch/a/A.Otaifi/j1j2_runs/r10_codeprobe
set -uo pipefail
R=/scratch/hpc-prf-ppdmrg/hpcalot/r10_codeprobe; I=$R/inputs; OUT=$R/out; mkdir -p $OUT
export GFMC_M1_CODE=$R/code/m1 G8_PROD8=$I/params_rb8.npz G8_CONSTS=$I/consts_rb8.json GB_THETA=$I/none GK_P10=$I/params_04150.npz GK_RBLIB=$R/code/m1 GK_X0_8=$I/X0_8.npy
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
{ echo job=$SLURM_JOB_ID; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum *.py m1/*.py); sha256sum $I/*; } > $OUT/run_metadata.txt
cd $R/code; PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python; rk=-1; rp=-1; rf=-1
$PY gradeL.py $OUT/P0 --mode P0 --params $I/params_04150.npz --params_sha efa87657 --M 1024 --dtau 0.1 --burn 5 --blocks 10 --seed 3101 --X0 $I/X0_L10.npy --wchunk 256 --save_X 15 --maxsec 300 > $OUT/P0.log 2>&1; rp=$?
echo "$(date -Is) PROGRESS P0 rc=$rp" >> $OUT/progress.txt
$PY -c "import numpy as np; z=np.load('$OUT/P0/Xblocks.npz'); np.save('$OUT/X0_F.npy', z['X'][-1])" && \
$PY gradeL.py $OUT/F --mode F --delta 0.1 --params $I/params_04150.npz --params_sha efa87657 --consts $I/consts_placeholder_L10.json --M 1024 --dtau 0.1 --burn 0 --blocks 10 --seed 3101 --X0 $OUT/X0_F.npy --wchunk 256 \
   --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 --precision f64 --maxsec 480 > $OUT/F.log 2>&1; rf=$?
echo "$(date -Is) PROGRESS known cases start" >> $OUT/progress.txt
timeout 720 $PY gradeL_known.py $OUT/known --M8 64 --blocks8 3 > $OUT/known.log 2>&1; rk=$?
echo "$(date -Is) PROGRESS known cases rc=$rk $(grep GRADEL_KNOWN $OUT/known.log)" >> $OUT/progress.txt
echo "PROBE_DONE job=$SLURM_JOB_ID known_rc=$rk P0_rc=$rp F_rc=$rf $(date -Is)" >> $OUT/probe_done.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit 0
