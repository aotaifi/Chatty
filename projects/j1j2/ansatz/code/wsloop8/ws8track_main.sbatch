#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=trk_m
#SBATCH --time=12:00:00
# stored-state track: pool p0 + amplitudes + jacobian sums + analysis.  usage: tools/submit.sh RUN ws8track_main.sbatch -p th-ws -c 6 --mem=24G --time=12:00:00 --dependency=afterok:<array id> --export=ALL,DATA=<dir>,TRACK_OUT=<json>
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; DATA=${DATA:?}; NT=${SLURM_CPUS_PER_TASK:-6}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=$DATA/numba_cache_main_${SLURM_JOB_ID:-x}; mkdir -p $NUMBA_CACHE_DIR
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
echo "job=${SLURM_JOB_ID:-x} host=$(hostname) cpus=$NT start=$(date -Is)"; (cd $C; git rev-parse HEAD; sha256sum ws8track.py)
cd $C; rc=0
for s in sample values jac analyze; do python3 ws8track.py $s $DATA || { rc=$?; echo "TRACK STAGE $s FAILED $rc"; break; }; done
echo "TRACK EXIT $rc"; rm -rf $NUMBA_CACHE_DIR; exit $rc
