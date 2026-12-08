#!/bin/bash
# r2_unit.sh TASK : one unit of the round-2 sign table.  env ROOT (has code/, inputs/), PY, OUTC (copy dir), CHUNK.  TASK 0 = K's rows (every 4th per chain, born0), 1 = PP's own rows (all, born0 + born1).
set -uo pipefail
T=$1; IN=$ROOT/inputs
case $T in
  0) NAME=K;  POOL="K:$IN/rows_K_born.npz:$IN/eval_K.npz:born0"; STRIDE=4;;
  1) NAME=PP; POOL="PP:$IN/pool_PP.npz:$IN/eval_PP.npz:born0,born1"; STRIDE=1;;
  *) echo "bad task $T"; exit 2;;
esac
O=$OUTC/$NAME; mkdir -p $O; t0=$(date +%s)
$PY $ROOT/code/pp8s_sign_r2.py $O --pool "$POOL" --stride $STRIDE --check 50 --chunk ${CHUNK:-128} --pp $IN/pp_params_final.npz --pp_consts $IN/pp_consts.json \
    --vmc_pooled $IN/vmc_pooled.json --K_consts $IN/K_consts.json > $O/run.log 2> $O/run.err; rc=$?
echo "COST $NAME wall_s $(( $(date +%s) - t0 )) host $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} job ${SLURM_JOB_ID:-?}" >> $O/run.log
echo "UNIT_DONE unit=$NAME rc=$rc $(date -Is)" >> $O/unit_done.txt
exit $rc
