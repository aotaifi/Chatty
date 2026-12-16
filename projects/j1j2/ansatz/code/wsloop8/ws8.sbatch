#!/bin/bash
#SBATCH --no-requeue
#SBATCH --job-name=ws8
#SBATCH --time=24:00:00
# WHOLE-STATE LOOP 8x8 round 1, CPU part.  usage: tools/submit.sh RUN ws8.sbatch -c 64 --mem=48G --time=HH:MM:SS --export=ALL,MODE=pool|loop|vmc|r2|r2known,TAG=r1|k0|brk,SUB=<subdir> --output=RUN/slurm/%x-%j.out
# RUN = runs/j1j2/wsloop_8x8/r1/<SUB>; big data in /scratch/a/A.Otaifi/wsloop_8x8_data/<SUB>; resumable (loop: stage checkpoints; pool/vmc/r2 rerun).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/wsloop8; SUB=${SUB:?}; R=${RUNDIR:-/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r1/$SUB}; DAT=/scratch/a/A.Otaifi/wsloop_8x8_data/$SUB
mkdir -p $DAT $R; NT=${SLURM_CPUS_PER_TASK:-8}
export WS_POOL=${POOL:-} ; [ -z "$WS_POOL" ] && unset WS_POOL; export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=$DAT/numba_cache
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
{ echo "job=${SLURM_JOB_ID:-x} mode=$MODE tag=${TAG:-} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; git rev-parse HEAD 2>/dev/null; sha256sum *.py ../ppsum8/ppsum8lib.py ../ppsum8/fit8.py); } >> $R/run_metadata.txt
cd $C; rc=0; O=$R/stdout_${MODE}_${TAG:-x}.txt
case $MODE in
  pool) python3 ws8fit.py pool $R $DAT >> $O 2>&1 || rc=$?; python3 ws8test.py >> $O 2>&1 || rc=$?; python3 ws8joint.py $R >> $O 2>&1 || rc=$? ;;
  poolk) python3 ws8fit.py pool $R $DAT >> $O 2>&1 || rc=$? ;;
  joint) python3 ws8joint.py $R >> $O 2>&1 || rc=$? ;;
  loop) python3 ws8fit.py loop $R $DAT $TAG ${LOOPARGS//_/ } >> $O 2>&1 || rc=$? ;;
  rnd)  python3 ws8rnd.py $R $DAT $TAG ${START:?} --E ${EV:?} --EP ${EPV:?} ${RNDARGS//_/ } >> $O 2>&1 || rc=$? ;;
  vmc)  python3 ws8vmc.py $R ${NPZ:?} --tag ${TAG:-psi1} >> $O 2>&1 || rc=$? ;;
  r2)   python3 ws8r2.py $R ${NPZ:?} >> $O 2>&1 || rc=$? ;;
  ep)   python3 ws8ep.py $R ${NPZ:?} >> $O 2>&1 || rc=$? ;;
  sdsel) python3 ws8sdsel.py $R $DAT ${START:?} >> $O 2>&1 || rc=$? ;;
  sdrnd) python3 ws8sdrnd.py $R $DAT $TAG ${START:?} ${RNDARGS//_/ } >> $O 2>&1 || rc=$? ;;
  r2rows) python3 ws8r2.py $R ${NPZ:?} --rows >> $O 2>&1 || rc=$? ;;
  r2known) python3 ws8r2.py $R x --known >> $O 2>&1 || rc=$? ;;
  *) echo "unknown MODE" >> $O; rc=2 ;;
esac
echo "WS8 EXIT $rc mode=$MODE" >> $O; exit $rc
