#!/bin/bash
#SBATCH --job-name=pf_vth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --no-requeue
# Gate V theorie race copy of the pool fit (= v_pdb.sbatch on an A40; partition, gres, --time set by launch_v_th.sh).  Code: CODEDIR (sha-pinned copy of pool_fit.py, cx_lib.py, rbmpp_lib.py).
# Sizing: round-5 pp2 A40 53.3 s/step (launch_r6_th.sh header) -> 1500 steps 22.2 h against 26 h wall (fit_sec 90000).  Memory: no Lab; the pp2 Jacobian as round 5 (64G).
# usage: v_th.sbatch RUN CODEDIR      runs  pool_fit.py fit RUN/round_1 RUN/spec_pool_fit.json; on success RUN/cx_r1.json {"done": true}
set -uo pipefail
RUN=$1; CODE=$2
L=/project/theorie/a/A.Otaifi/Chatty/runs
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
PY=$L/a40slice/venv_jax_0.8.2/bin/python
export PYTHONPATH=/project/theorie/a/A.Otaifi/Chatty/runs/compress6/code
{ echo "job_id=${SLURM_JOB_ID}"; echo "host=$(hostname)"; echo "started=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } >> "$RUN/run_metadata.txt"
cd "$CODE"
$PY -c "import jax; d=jax.devices(); print(d); assert d[0].platform in ('gpu','cuda'), d" >> "$RUN/run_metadata.txt" 2>&1 || { echo "no CUDA device" >> "$RUN/run_metadata.txt"; exit 3; }
$PY pool_fit.py fit "$RUN/round_1" "$RUN/spec_pool_fit.json"; rc=$?
echo "pool_fit_exit=$rc finished=$(date -Is)" >> "$RUN/run_metadata.txt"
if [ $rc = 0 ]; then
  $PY - "$RUN" <<'PY'
import json, sys
R = sys.argv[1]; d = json.load(open(f'{R}/round_1/pool_fit.json')); f = d['fit']
ok = bool(d.get('done')) and f['steps'] == d['spec']['max_steps'] and not d.get('stop')
out = dict(driver='pool_fit.py', done=ok, fit=dict(steps=f['steps'], median_sec_per_step=f['median_sec_per_step'], acceptance_all=f['acceptance_all'], L_ho_step0=f['curve'][0]['L_ho'],
           L_ho_final=f['L_ho_final'], saved_steps=f['saved_steps'], theta_bar_sha256=f['theta_bar_sha256']))
if not ok: out['stop'] = 'pool_fit not done or wrong step count'
json.dump(out, open(f'{R}/cx_r1.json', 'w'), indent=1)
PY
fi
exit $rc
