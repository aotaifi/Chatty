#!/bin/bash
# pp8s_unit.sh UNIT : one work unit of the pure-PP 8x8 stage A (PI task 2026-12-08 18:06; run dir runs/j1j2/pp8_pure/stageA), same on every placement.
#   UNIT 0   : FN grades of round 0 (s3_grade kind P0) for chains j = 0..7 (sequential), then part B: Born pool of the PP on GPU (pp8s_bornpool.py,
#              1024 chains x 128 rows, thin 4) and the sign tables (pp8s_sign.py) on K's Born pool (rows_K_born, cached lnB_K) and on the PP pool.
#   UNIT 1-8 : FN grade of round 1 (s3_grade kind X1 = Re[w PP (1 + alpha (E_L - E))], PP consts) for chain j = UNIT - 1.
# Chain j: seed 3101+j, X0 = inputs/X0_pair_j.npy, M 256, burn 30 + 260 post-burn blocks, two-swap f64 (r8x8_poor grade protocol).
# env: ROOT (stageA tree on this machine: inputs/, code/), OUTC (output dir of this copy), PY (jax 0.8.2 venv python), PLACE (label).
# Writes OUTC/unit_<UNIT>/... and one line 'UNIT_DONE unit=<UNIT> rc=<rc> place=<PLACE> ...' to OUTC/unit_<UNIT>/unit_done.txt.
set -uo pipefail
U=$1; : ${ROOT:?} ${OUTC:?} ${PY:?}; PLACE=${PLACE:-?}; I=$ROOT/inputs; C=$ROOT/code/ansatz; O=$OUTC/unit_$U; mkdir -p $O
PP=$I/pp_params_final.npz; CC=$I/pp_consts.json
export GFMC_M1_CODE=$ROOT/code/m1 G8_PROD8=$PP G8_PROD8_SHA=$(sha256sum $PP | cut -d' ' -f1) G8_CONSTS=$CC VMC_DIR=$ROOT/code/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=${JAXC:-$OUTC/jaxcache} JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
BLOCKS=${BLOCKS:-260}; BURN=${BURN:-30}
{ echo "unit=$U place=$PLACE job=${SLURM_JOB_ID:-} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
  (cd $C && sha256sum *.py); sha256sum $I/*; } > $O/run_metadata.txt
[ -n "${UNIT_TEST_CPU:-}" ] && export G8_ALLOW_CPU=1 JAX_PLATFORMS=cpu   # CPU placement (pp8s_cpu.sbatch) and functional tests: JAX on CPU
[ -n "${UNIT_TEST_CPU:-}" ] || $PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $O/run_metadata.txt 2>&1 || { echo "$(date -Is) UNIT_DONE unit=$U rc=3 place=$PLACE no CUDA device" >> $O/unit_done.txt; exit 3; }
grade() {  # kind j
  local K=$1 j=$2 D=$O/${1}_$2; mkdir -p $D
  (cd $C && $PY s3_grade.py $D --kind $K --params $PP --consts $CC --X0 $I/X0_pair_$j.npy --M 256 --blocks $BLOCKS --burn $BURN --seed $((3101 + j)) > $D/s3_grade.log 2>&1); local rc=$?
  echo "$(date -Is) GRADE_DONE name=${K}_$j rc=$rc place=$PLACE $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $O/grade_done.txt; return $rc
}
rc=0
if [ "$U" = 0 ]; then
  for j in ${P0_CHAINS:-0 1 2 3 4 5 6 7}; do grade P0 $j || rc=$?; done
  t0=$(date +%s); (cd $C && $PY pp8s_bornpool.py $O/B/pool --params $PP --chains ${POOL_CHAINS:-1024} --therm 300 --nsamp ${POOL_NSAMP:-128} --thin 4 --seed 1) > $O/B_pool.log 2>&1 || rc=11
  echo "$(date -Is) PROGRESS COST stage bornpool wall_s $(( $(date +%s) - t0 ))" >> $O/B_cost.txt
  t0=$(date +%s); (cd $C && $PY pp8s_sign.py $O/B/sign --pp $PP --pp_consts $CC --K $I/K_params_final.npz --K_consts $I/K_consts.json \
      --pool K:$I/rows_K_born.npz:$I/lnB_BK_onK.npz:born0 --pool PP:$O/B/pool/pool.npz::born0,born1 --nboot 200 ${SIGN_EXTRA:-}) > $O/B_sign.log 2>&1 || rc=12
  echo "$(date -Is) PROGRESS COST stage sign wall_s $(( $(date +%s) - t0 ))" >> $O/B_cost.txt
else
  grade X1 $((U - 1)) || rc=$?
fi
echo "$(date -Is) UNIT_DONE unit=$U rc=$rc place=$PLACE gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" >> $O/unit_done.txt
exit $rc
