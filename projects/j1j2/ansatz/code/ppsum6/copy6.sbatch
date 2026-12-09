#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=10:00:00
#SBATCH -c 64
#SBATCH --hint=nomultithread
#SBATCH --mem=128G
#SBATCH -p cluster
#SBATCH --job-name=copy6
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_6x6/slurm/%x-%j.out
# ppsum_6x6: sampled repeated-copy test, graded exactly. usage: sbatch [--export=ALL,MODE=timing | --export=ALL,MODE=arm,ARM=...] copy6.sbatch, or args timing | arm <fixed5|fixed3|grow|control>
# timing = exact known case (known.json) + fixed5 round 1 (MAXROUNDS=1); arm = all rounds of one arm (resumes from <arm>.json).
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_6x6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/ppsum6
DAT=/scratch/a/A.Otaifi/ppsum_6x6_data
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1
export DELTA=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/delta_today.md
MODE=${1:-${MODE:-}}; ARM=${2:-${ARM:-}}
O=$R/copy6_${MODE}${ARM:+_$ARM}.stdout
{ echo "job=${SLURM_JOB_ID:-x} mode=$MODE $ARM host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py ../pp6_exact/pp6lib.py ../pp6_exact/rounds.py); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
rc=0
if [ "$MODE" = timing ]; then
  [ -f $R/known.json ] || python3 copy6.py known $R $DAT >> $O 2>&1 || rc=$?
  [ $rc -eq 0 ] && { MAXROUNDS=1 python3 copy6.py arm $R $DAT fixed5 >> $O 2>&1 || rc=$?; }
elif [ "$MODE" = inv ]; then
  python3 inv6.py fit6 $R $DAT >> $O 2>&1 || rc=$?
else
  python3 copy6.py arm $R $DAT $ARM >> $O 2>&1 || rc=$?
fi
echo "COPY6 EXIT $rc" >> $O; exit $rc
