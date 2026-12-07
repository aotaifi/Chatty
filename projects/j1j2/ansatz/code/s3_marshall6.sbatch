#!/bin/bash
#SBATCH --job-name=s3_marsh6
#SBATCH --partition=th-night
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --hint=nomultithread
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/a/A.Otaifi/j1j2_runs/s3_marshall6/slurm-%j.out
# SIGNED-GRADER known case, 6x6 (s3_marshall6.py): signs marshall (true, ref -0.499166539), psi0 (true, ref E0+1.609e-6), plus (BROKEN, sign ignored), one seed per job (env SEED; submit SEED=1 and SEED=2), M 1024, burn 100, 1000 blocks; 3 single-thread processes.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp" OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
L=/scratch/a/A.Otaifi/j1j2_runs/s3_marshall6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code; PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
SEED=${SEED:?SEED}
mkdir -p $L/out; { echo job=$SLURM_JOB_ID; hostname; date -Is; sha256sum $C/s3_marshall6.py; } > $L/out/run_metadata_$SEED.txt; T0=$(date +%s)
for s in marshall psi0 plus; do for seed in $SEED; do
  $PY $C/s3_marshall6.py $L/out/${s}_$seed --sign $s --seed $seed --M 1024 --burn 100 --blocks 1000 > $L/out/${s}_$seed.log 2>&1 &
done; done
wait
grep -h '^MARSHALL6' $L/out/*.log > $L/out/summary.txt  # both jobs write it; the later one sees all six lines
echo "$(date -Is) S3_MARSHALL6_DONE seed=$SEED wall_s=$(( $(date +%s) - T0 )) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) n_lines=$(wc -l < $L/out/summary.txt)" | tee -a $L/out/progress.txt
