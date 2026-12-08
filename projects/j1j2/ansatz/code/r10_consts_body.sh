#!/bin/bash
# 10x10 B_0 constants (alpha_1, E_1, w): experiments/gfmc_fn_lattice/vmc_moments.py UNCHANGED (sha 937f0ed8; ran at L = 10 on 2026-10-24, pilot_a40_L10_17485251) with M1's CLI
# (launch_m13b.sh stage V: --chains 1024 --seeds 1,2 --chunk 256) with --sweeps 5 per seed and --stageA_sweeps 8 (lead 12-08: alpha, E_1 need only a few %; X1 is a valid FN guide at any alpha, the loss from an alpha error is second order).  B_0 = rbL10_prod params_04150.  Called by r10_consts_{pdb,lmu}.sbatch with R, PY set.
set -uo pipefail
: ${R:?R}; : ${PY:?PY}; : ${MAXSEC_SEED:?MAXSEC_SEED}
I=$R/inputs; OUT=$R/consts; mkdir -p $OUT
{ echo job=${SLURM_JOB_ID:-none}; hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date -Is; (cd $R/code; sha256sum vmc_moments.py rbmpp_lib.py); sha256sum $I/params_04150.npz; } > $OUT/run_metadata.txt
cd $R/code
$PY vmc_moments.py $OUT --params $I/params_04150.npz --L 10 --proj translations --chains 1024 --sweeps 5 --stageA_sweeps 8 --seeds 1,2 --chunk 256 --maxsec_seed $MAXSEC_SEED > $OUT/stdout.txt 2>&1; rc=$?
echo "CONSTS_DONE job=${SLURM_JOB_ID:-none} rc=$rc $(date -Is)" >> $OUT/consts_done.txt
sacct -j ${SLURM_JOB_ID:-0} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit 0
