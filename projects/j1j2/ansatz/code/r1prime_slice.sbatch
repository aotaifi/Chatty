#!/bin/bash
#SBATCH --job-name=r1p_slice
#SBATCH --partition=cip
#SBATCH --gres=gpu:a40-24gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=36G
#SBATCH --time=48:00:00
#SBATCH --no-requeue
# R1' fit, copy (a): theorie cip a40-24gb vGPU slice.  Same fit as R1 (b2r1_pdb.sbatch) on the s306 pool, start (ii), 'simple' code.  Measured on the B_pool mini-pool: 98.7 s/step clean (job 17951020),
# 16.8 GB of 24 GB; 1500 steps = 148000 s = 41 h; fit_sec 165000 (spec) against 172800 s wall.  jax 0.8.2 venv (a40-NNgb slices work only with it), memory fraction 0.85.
# usage: r1prime_slice.sbatch RUN     runs  RUN/code/b2_prep.py fit RUN/round_1 RUN/spec_r1prime.json
set -uo pipefail
RUN=$1
export OMPI_MCA_pml=ob1 OMPI_MCA_btl="vader,self,tcp"
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=/scratch/a/A.Otaifi/ansatz_runs/r1prime_placement/jaxcache JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
export G8_PROD8=/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s306/train/params_final.npz G8_PROD8_SHA=45fa54e601bcf9c1fc79d24825066e9f58bbabca855b6a0de88ce6e120c36c5d G8_CONSTS=/project/theorie/a/A.Otaifi/runs/j1j2/base_s306_p0/inputs/consts_s306.json
PY=/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python
{ echo "job_id=${SLURM_JOB_ID}"; echo "host=$(hostname)"; echo "started=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } >> "$RUN/run_metadata.txt"
cd "$RUN/code"
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> "$RUN/run_metadata.txt" 2>&1 || { echo "no CUDA device" >> "$RUN/run_metadata.txt"; exit 3; }
$PY -u b2_prep.py fit "$RUN/round_1" "$RUN/spec_r1prime.json"; rc=$?
echo "b2_prep_fit_exit=$rc finished=$(date -Is)" >> "$RUN/run_metadata.txt"
if [ $rc = 0 ]; then
  $PY - "$RUN" <<'PY'
import json, sys
R = sys.argv[1]; d = json.load(open(f'{R}/round_1/pool_fit.json')); f = d['fit']
ok = bool(d.get('done')) and f['steps'] == d['spec']['max_steps'] and not d.get('stop')
out = dict(driver="b2_prep.py fit (pool_fit.py arm pp8), R1' slice copy", done=ok, fit=dict(steps=f['steps'], median_sec_per_step=f['median_sec_per_step'], acceptance_all=f['acceptance_all'],
           L_ho_step0=f['curve'][0]['L_ho'], L_ho_final=f['L_ho_final'], saved_steps=f['saved_steps'], theta_bar_sha256=f['theta_bar_sha256'], theta_tail=d.get('theta_tail')))
if not ok: out['stop'] = 'pool_fit not done or wrong step count (fit_sec reached?)'
json.dump(out, open(f'{R}/cx_r1.json', 'w'), indent=1)
PY
fi
exit $rc
