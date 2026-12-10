#!/bin/bash
#SBATCH --no-requeue
#SBATCH --time=24:00:00
#SBATCH -c 16
#SBATCH --hint=nomultithread
#SBATCH --mem=200G
#SBATCH -p cip
#SBATCH --job-name=symK6
#SBATCH --output=/project/theorie/a/A.Otaifi/runs/j1j2/symK_6x6/slurm/%x-%j.out
# symK_6x6: exact T x flip sector tables (126M states), psi (stored 'simple' RBM+PP networks) vs P psi (full point group). usage: sbatch symk6.sbatch
# stages are skipped when their output exists (resume): build -> DAT/*.npy; known -> symK_known.json; net A/PP/B2 -> symK_<tag>.json
set -uo pipefail
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
R=/project/theorie/a/A.Otaifi/runs/j1j2/symK_6x6; C=/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/symK6
DAT=/scratch/a/A.Otaifi/symK_6x6_data; RB=/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs
NT=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=$NT PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/scratch/a/A.Otaifi/numba_cache_symk6
mkdir -p $NUMBA_CACHE_DIR $R/slurm
O=$R/symk6.stdout
{ echo "job=${SLURM_JOB_ID:-x} host=$(hostname) start=$(date -Is) cpus=$NT"; lscpu | grep 'Model name'; (cd $C; sha256sum *.py); } >> $R/run_metadata.txt
source /project/theorie/a/A.Otaifi/ai-env/bin/activate
cd $C
rc=0
[ -f $DAT/meta.json ] || python3 run6.py build 6 $DAT >> $O 2>&1 || rc=$?
[ $rc -eq 0 ] && { [ -f $R/symK_known.json ] || python3 run6.py known 6 $DAT $R >> $O 2>&1 || rc=$?; }
[ $rc -eq 0 ] && { [ -f $R/symK_A.json ] && grep -q E_FN_Ppsi $R/symK_A.json || python3 run6.py net 6 $DAT A $RB/rpT4_sr2_17164867/params_final.npz simple $R 1 >> $O 2>&1 || rc=$?; }
[ $rc -eq 0 ] && { [ -f $R/symK_PP.json ] && grep -q E_FN_psi $R/symK_PP.json || python3 run6.py net 6 $DAT PP $RB/rpT1_pp_17163493/params_final.npz simple $R >> $O 2>&1 || rc=$?; }
[ $rc -eq 0 ] && { [ -f $R/symK_B2.json ] && grep -q E_FN_psi $R/symK_B2.json || python3 run6.py net 6 $DAT B2 $RB/rpT3d_17164043/params_00095.npz simple $R >> $O 2>&1 || rc=$?; }
echo "SYMK6 EXIT $rc" >> $O; exit $rc
