#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=cand6A
#SBATCH -p cluster
#SBATCH -c 48
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/partA/slurm/%x-%j.out
# candidate pieces 6x6 part (A): prep (targets at orbit reps, skipped if present) -> resumable pass (et6_lib.fused, 144 bond copies) -> post.
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/partA; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/imitation6
NT=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1 NUMBA_NUM_THREADS=$NT OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/cand6_data/numba_cache_${SLURM_JOB_ID:-x}
mkdir -p $R/slurm /scratch/a/A.Otaifi/cand6_data; source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; git rev-parse HEAD; sha256sum il_cand6A.py ../exacttables/et6_lib.py); } >> $R/run_metadata.txt
cd $C; rc=0
[ -f /scratch/a/A.Otaifi/cand6_data/reps_partA.npz ] || { python3 il_cand6A.py prep $R >> $R/stdout.txt 2>&1 || rc=$?; }
[ $rc -eq 0 ] && { python3 il_cand6A.py pass $R >> $R/stdout.txt 2>&1 || rc=$?; }
[ $rc -eq 0 ] && { python3 il_cand6A.py post $R >> $R/stdout.txt 2>&1 || rc=$?; }
echo "CAND6A EXIT $rc" >> $R/stdout.txt; rm -rf /scratch/a/A.Otaifi/cand6_data/numba_cache_${SLURM_JOB_ID:-x}; exit $rc
