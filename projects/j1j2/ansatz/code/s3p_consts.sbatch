#!/bin/bash
#SBATCH --job-name=s3p_consts
#SBATCH --partition=cip,inter
#SBATCH --gres=gpu:a40:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
# usage: sbatch --export=ALL,JOB=B0|M1known --output=<run>/consts/<JOB>/slurm-%j.out s3p_consts.sbatch.  vmc_moments.py (937f0ed8, the code that made M1's consts.json) with M1's CLI: 1024 chains, chunk 256, seeds 1,2 x 80 sweeps (B0); M1known: M1 params, seeds 3,4 x 40 sweeps (the known case).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 OMP_NUM_THREADS=8
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
JOB=${JOB:?JOB}; R=/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/consts/$JOB; OUT=$R/out; mkdir -p $OUT
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python; CODE=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice
{ echo job_id=$SLURM_JOB_ID job=$JOB; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date -Is; sha256sum $CODE/vmc_moments.py $CODE/../rbmpp_6x6/rbmpp_lib.py; } > $OUT/run_metadata.txt
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> $OUT/run_metadata.txt 2>&1 || { echo "no CUDA device" >> $OUT/run_metadata.txt; exit 3; }
case $JOB in
 B0)      P=/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz; SEEDS=1,2; SW=80;;
 M1known) P=/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz; SEEDS=3,4; SW=40;;
esac
sha256sum $P >> $OUT/run_metadata.txt
cd $CODE; $PY vmc_moments.py $OUT --params $P --L 8 --proj translations --chains 1024 --sweeps $SW --seeds $SEEDS --chunk 256 > $OUT/stdout.txt 2>&1; rc=$?
echo "exit=$rc finished=$(date -Is)" >> $OUT/run_metadata.txt; [ $rc = 0 ] && echo "CONSTS_DONE exit=$rc" >> $OUT/progress.txt
sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,State -P >> $OUT/run_metadata.txt 2>/dev/null
exit $rc
