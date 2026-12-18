#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=ws8r5x
#SBATCH --time=04:00:00
# ROUND 5 pre-score, analysis with the outlier walker removed (master only).  usage: tools/submit.sh RUN ws8r5x.sbatch -p th-ws -c 6 --mem=22G --time=04:00:00 --export=ALL,RUNDIR=<run>,WX=847
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; R=${RUNDIR:?}; D=/scratch/a/A.Otaifi/wsloop_8x8_data/r5pre; DX=${D}_excl; NT=6
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=$D/numba_cache_master NW4=1023
source /project/theorie/a/A.Otaifi/ai-env/bin/activate; cd $C; rc=0
python3 ws8r5_excl.py $D /project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r5pre/main $DX $R ${WX:?} >> $R/stdout_main.txt 2>&1 || rc=$?
[ $rc -eq 0 ] && { echo "PROGRESS filtered" >> $R/stdout_main.txt; python3 ws8r5.py $R $DX --phases analysis >> $R/stdout_main.txt 2>&1 || rc=$?; }
echo "WS8R5X EXIT $rc" >> $R/stdout_main.txt; exit $rc
