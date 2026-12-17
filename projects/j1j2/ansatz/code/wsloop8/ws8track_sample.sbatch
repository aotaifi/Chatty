#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=trk_s
#SBATCH --time=12:00:00
# stored-state track, sampling array: task i = state in (p1 p2 p3 p4p p4s).  usage: tools/submit.sh RUN ws8track_sample.sbatch -p th-ws -c 6 --mem=8G --time=12:00:00 --array=0-4 --export=ALL,DATA=<dir>
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; DATA=${DATA:?}; NT=${SLURM_CPUS_PER_TASK:-6}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1
export NUMBA_CACHE_DIR=$DATA/numba_cache_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}; mkdir -p $NUMBA_CACHE_DIR $DATA
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
ST=(p1 p2 p3 p4p p4s); export STATES=${ST[${SLURM_ARRAY_TASK_ID:-0}]}
echo "job=${SLURM_JOB_ID:-x} task=${SLURM_ARRAY_TASK_ID:-0} host=$(hostname) cpus=$NT start=$(date -Is) state=$STATES"; (cd $C; git rev-parse HEAD; sha256sum ws8track.py ws8lib.py ws8sdlib.py ../ppsum8/ppsum8lib.py)
cd $C; python3 ws8track.py sample $DATA; rc=$?; rm -rf $NUMBA_CACHE_DIR; exit $rc
