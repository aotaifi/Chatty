#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --time=08:00:00
# K5 FN grade: guide chi(f, b1, b2) (K5Guide, table kernel).  Array task j = chain j (seed 3101+j, X0_pair_j of r4/grade_seed/inputs, M 256), as k4_grade.sbatch.
# env ARM (output $RUN/grade/$ARM/ST_j), CFG (json: f_npz, b1, b2, E1, E2), BLOCKS (260), BURN (30).  Partition/gres on the submit line.
# usage: tools/submit.sh RUN k5_grade.sbatch --array=0-3 --partition=cip --gres=gpu:a40-16gb:1 --export=ALL,ARM=t,CFG=... --time=08:00:00 --job-name=k5g_t --output=RUN/slurm/%x-%A_%a.out
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
J=${SLURM_ARRAY_TASK_ID:?}; ARM=${ARM:?}; CFG=${CFG:?}; R=${RUN:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k5}; K4I=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k4/inputs; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/k5
SNAP=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; X0=/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/grade_seed/inputs/X0_pair_$((J % 12)).npy
D=$R/grade/$ARM/ST_$J; mkdir -p $D $R/jaxcache; export K5_ARM=$ARM
eval $($PY -c "import json;c=json.load(open('$CFG'));print('export K5_B1=%r K5_B2=%r K5_E1=%r K5_E2=%r K5_F=%s'%(c['b1'],c['b2'],c['E1'],c['E2'],c['f_npz']))")
export GFMC_M1_CODE=$SNAP/m1 WS_SNAP=$SNAP G8_PROD8=$K4I/psi3_params.npz G8_PROD8_SHA=$(sha256sum $K4I/psi3_params.npz | cut -d' ' -f1) G8_CONSTS=$K4I/consts_k4.json VMC_DIR=$SNAP/experiments/gfmc_fn_lattice
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=4 JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR=$R/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
{ echo "chain=$J arm=$ARM cfg=$CFG b1=$K5_B1 b2=$K5_B2 E1=$K5_E1 E2=$K5_E2 f=$K5_F job=${SLURM_JOB_ID:-} host=$(hostname) $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; sha256sum $CFG $K5_F $X0 $C/k5lib.py $C/k5_chain.py; } >> $D/run_metadata.txt
cd $SNAP/ansatz; $PY $C/k5_chain.py $D --kind P0 --params $K4I/psi3_params.npz --consts $K4I/consts_k4.json --X0 $X0 --M 256 --blocks ${BLOCKS:-260} --burn ${BURN:-30} --seed $((3101 + J)) --wchunk 64 > $D/s3_grade.log 2>&1; rc=$?
echo "$(date -Is) GRADE_DONE arm=$ARM name=ST_$J rc=$rc $(grep -h 'COST stage grade' $D/progress.txt 2>/dev/null | tail -1 | cut -c1-220)" >> $R/grade_done.txt; exit $rc
