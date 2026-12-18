#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=ws8r5
#SBATCH --time=04:00:00
# ROUND 5 PRE-SCORE 8x8 master (ws8r5.py): queues the pool tasks, collects, analyses.  usage: tools/submit.sh RUN ws8r5.sbatch -p th-ws -c 6 --mem=22G --time=04:00:00 --export=ALL,POOL=<dir>,NCORES_TOTAL=<cores of master + workers>,CAP_CORE_H=580
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; R=${RUNDIR:?}; DAT=/scratch/a/A.Otaifi/wsloop_8x8_data/r5pre; mkdir -p $DAT $R; NT=${SLURM_CPUS_PER_TASK:-6}
export WS_POOL=${POOL:?} OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=$DAT/numba_cache_master
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; (cd $C; git rev-parse HEAD 2>/dev/null; sha256sum ws8r5.py ws8r5lib.py ws8r5ops.py ws8pool.py ws8sdlib.py ws8seed.py ws8lib.py ws8be.py ../ppsum8/ppsum8lib.py); } >> $R/run_metadata.txt
cd $C; rc=0; python3 ws8r5.py $R $DAT --phases ${PHASES:-sample,data,analysis,stop} >> $R/stdout_main.txt 2>&1 || rc=$?
touch $WS_POOL/STOP; echo "WS8R5 EXIT $rc" >> $R/stdout_main.txt; exit $rc
