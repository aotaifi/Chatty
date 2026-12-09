#!/bin/bash
# pp_hop3_r2_unit.sh WHAT IDX : one work unit of the 8x8 pure-PP round-2 fixed-node grades (runs/j1j2/pp8_pure/r2_grades), same on every placement.
#   WHAT = mom  : IDX = part 0..3: P_m(x), m <= 3, on Born rows IDX*16384 .. +16383 of the stored Born pool of the PP (pp_hop3_born_px.py) -> $OUTC/mom/part_IDX/px.npz
#   WHAT = loop : chain j = IDX (0..7): guide (p0, c1, c2) = the exact round-2 loop state (the probe's coefficients), E = consts E;      -> $OUTC/loop/c<j>/
#   WHAT = lan2 : chain j = IDX: guide = Lanczos p = 2 coefficients (p0 = 1, c1, c2) read from $ROOT/lan2_coef.txt ('p0 c1 c2');        -> $OUTC/lan2/c<j>/
# chain j: seed 3101+j, X0 = inputs/X0_pair_j.npy, M 256, dtau 0.1, burn 30 + 260 blocks, pp_hop3_r2_chain.py (file-driven stop: touch $ROOT/stop_<WHAT>).
# env: ROOT (tree with inputs/, code/), OUTC (output root of this copy), PY (jax venv python), PLACE (label), optional JAXC, MAXSEC.
set -uo pipefail
W=$1; U=$2; : ${ROOT:?} ${OUTC:?} ${PY:?}; PLACE=${PLACE:-?}; I=$ROOT/inputs; C=$ROOT/code
export GFMC_M1_CODE=$C/m1 R2_STOPFILE=$ROOT/stop_$W
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=${JAXC:-$OUTC/jaxcache} JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
if [ "$W" = mom ]; then O=$OUTC/mom/part_$U; else O=$OUTC/$W/c$U; fi; mkdir -p $O
{ echo "what=$W idx=$U place=$PLACE job=${SLURM_JOB_ID:-} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
  (cd $C && sha256sum pp_hop3*.py gfmc_aug8.py s3_lib.py grade_hl.py); sha256sum $I/pp_params_final.npz $I/pp_consts.json $I/X0_pair_$([ "$W" = mom ] && echo 0 || echo $U).npy; [ -f $ROOT/lan2_coef.txt ] && cat $ROOT/lan2_coef.txt; } > $O/run_metadata.txt 2>&1
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $O/run_metadata.txt 2>&1 || { echo "$(date -Is) UNIT_DONE what=$W idx=$U rc=3 place=$PLACE no CUDA device" >> $O/unit_done.txt; exit 3; }
rc=0
if [ "$W" = mom ]; then
  (cd $C && $PY pp_hop3_born_px.py $O --pp $I/pp_params_final.npz --pool $I/pool_PP_born.npz --start $((U * 16384)) --nrows 16384) > $O/px.log 2>&1; rc=$?
else
  if [ "$W" = loop ]; then GA="--p0 0.9763563762483948 --c1 -0.46552684561859226 --c2 0.05439137841017993 --E -31.782981881241973"
  else read p0 c1 c2 < $ROOT/lan2_coef.txt; GA="--p0 $p0 --c1 $c1 --c2 $c2 --E -31.782981881241973"; fi
  (cd $C && $PY pp_hop3_r2_chain.py $O --pp $I/pp_params_final.npz --consts $I/pp_consts.json --X0 $I/X0_pair_$U.npy $GA --M 256 --dtau 0.1 --blocks ${BLOCKS:-260} --burn ${BURN:-30} --seed $((3101 + U)) --maxsec ${MAXSEC:-19000}) > $O/chain.log 2>&1; rc=$?
fi
echo "$(date -Is) UNIT_DONE what=$W idx=$U rc=$rc place=$PLACE $(grep -h 'COST stage grade' $O/progress.txt 2>/dev/null | tail -1 | cut -c1-200) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" >> $O/unit_done.txt
exit $rc
