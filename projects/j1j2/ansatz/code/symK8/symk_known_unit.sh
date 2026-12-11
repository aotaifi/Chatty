#!/bin/bash
# symK_8x8 known cases + rates (2026-12-10).  usage: symk_known_unit.sh UNIT   with env R (run base on this machine), PY, KB (K-baseline code snapshot dir), SITE.
#  UNIT T: bit identity on seed 3101, X0_pair_0, M 256, burn 0, 3 blocks: (a) K-baseline code snapshot grade_hl.py --net B0 --mode K (the code that made E_K),
#          (b) s3_grade --kind X1 (npz projection = translations), (c) s3_grade --kind X1 --proj translations; then (d) --proj full 3 blocks: s/block K vs PK on this card.
#  UNIT E: s3_grade X1 --proj translations, seed 9101, X0_pair_1, burn 30 + 60 blocks (short-run energy vs E_K = -0.4989409(41)).
#  UNIT F: s3_grade X1 --proj full,          seed 9102, X0_pair_2, burn 10 + 10 blocks (PK, short).
#  UNIT B: s3_grade X1 --proj full_permbroken (BROKEN), seed 9103, X0_pair_3, burn 10 + 10 blocks.
#  All: K params (0520c5be), K-baseline consts (alpha -0.1754318715, E -31.915135844), two-swap f64 dedup tswc 32 audit 2 tol 1e-11, dtau 0.1.
set -uo pipefail
U=${1:?unit}; R=${R:?}; PY=${PY:?}; KB=${KB:?}; SITE=${SITE:-?}
I=$R/inputs; CODE=$R/code; OUT=$R/known/$SITE; mkdir -p $OUT
P=$I/K_params_final.npz; C=$I/K_consts_Kbase.json
export GFMC_M1_CODE=$CODE/m1 G8_PROD8=$P G8_CONSTS=$C
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
COMMON="--ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11"
{ echo "unit=$U site=$SITE job=${SLURM_JOB_ID:-} host=$(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; (cd $CODE; sha256sum *.py m1/*.py); (cd $KB; sha256sum *.py); sha256sum $P $C $I/X0_pair_*.npy; } > $OUT/meta_$U.txt
s3() { local name=$1; shift; (cd $CODE; $PY s3_grade.py $OUT/$name --kind X1 --params $P --consts $C --M 256 $COMMON "$@" > $OUT/$name.log 2>&1); local rc=$?; echo "$(date -Is) RUN_DONE $name rc=$rc $(grep -h 'COST stage grade' $OUT/$name/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $OUT/done.txt; return $rc; }
case $U in
  T) (cd $KB; $PY grade_hl.py $OUT/T_hlK --net B0 --mode K --M 256 --blocks 3 --burn 0 --seed 3101 --X0 $I/X0_pair_0.npy --wchunk 256 $COMMON --precision f64 > $OUT/T_hlK.log 2>&1); echo "$(date -Is) RUN_DONE T_hlK rc=$?" >> $OUT/done.txt
     s3 T_s3X1 --blocks 3 --burn 0 --seed 3101 --X0 $I/X0_pair_0.npy
     s3 T_s3X1t --proj translations --blocks 3 --burn 0 --seed 3101 --X0 $I/X0_pair_0.npy
     s3 T_s3full --proj full --blocks 3 --burn 0 --seed 3101 --X0 $I/X0_pair_0.npy || s3 T_s3full_w64 --proj full --wchunk 64 --blocks 3 --burn 0 --seed 3101 --X0 $I/X0_pair_0.npy
     (cd $CODE; $PY symk_compare.py $OUT > $OUT/compare.txt 2>&1); echo "$(date -Is) RUN_DONE compare rc=$?" >> $OUT/done.txt ;;
  E) s3 E_X1t --proj translations --blocks 60 --burn 30 --seed 9101 --X0 $I/X0_pair_1.npy ;;
  F) s3 F_full --proj full --blocks 10 --burn 10 --seed 9102 --X0 $I/X0_pair_2.npy || s3 F_full_w64 --proj full --wchunk 64 --blocks 10 --burn 10 --seed 9102 --X0 $I/X0_pair_2.npy ;;
  B) s3 B_broken --proj full_permbroken --blocks 10 --burn 10 --seed 9103 --X0 $I/X0_pair_3.npy || s3 B_broken_w64 --proj full_permbroken --wchunk 64 --blocks 10 --burn 10 --seed 9103 --X0 $I/X0_pair_3.npy ;;
  *) echo "bad unit $U"; exit 3 ;;
esac
echo "$(date -Is) UNIT_DONE $U site=$SITE" >> $OUT/done.txt
