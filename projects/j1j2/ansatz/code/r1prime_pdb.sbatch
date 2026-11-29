#!/bin/bash
#SBATCH --job-name=pf_r1p
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
# R1' fit, copy (b): Paderborn H100 (default QoS cont).  Same fit as R1 (b2r1_pdb.sbatch) on the s306 pool, start (ii), 'simple' code (256 images; H100 NOT measured at 'simple': ~8 s/step if linear in images,
# R1 translations 4.1 s/step) -> 1500 steps ~ 3.4 h; fit_sec 25000 (6.9 h) against 8 h wall.  Memory as R1 (64G host, mem fraction 0.92).
# usage: r1prime_pdb.sbatch RUN     runs  codeR1P/b2_prep.py fit RUN/round_1 RUN/spec_r1prime.json
set -uo pipefail
RUN=$1
B=/scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
{ echo "job_id=${SLURM_JOB_ID}"; echo "host=$(hostname)"; echo "started=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } >> "$RUN/run_metadata.txt"
cd $B/codeR1P
$PY -u b2_prep.py fit "$RUN/round_1" "$RUN/spec_r1prime.json"; rc=$?
echo "b2_prep_fit_exit=$rc finished=$(date -Is)" >> "$RUN/run_metadata.txt"
if [ $rc = 0 ]; then
  $PY - "$RUN" <<'PY'
import json, sys
R = sys.argv[1]; d = json.load(open(f'{R}/round_1/pool_fit.json')); f = d['fit']
ok = bool(d.get('done')) and f['steps'] == d['spec']['max_steps'] and not d.get('stop')
out = dict(driver="b2_prep.py fit (pool_fit.py arm pp8), R1' Paderborn copy", done=ok, fit=dict(steps=f['steps'], median_sec_per_step=f['median_sec_per_step'], acceptance_all=f['acceptance_all'],
           L_ho_step0=f['curve'][0]['L_ho'], L_ho_final=f['L_ho_final'], saved_steps=f['saved_steps'], theta_bar_sha256=f['theta_bar_sha256'], theta_tail=d.get('theta_tail')))
if not ok: out['stop'] = 'pool_fit not done or wrong step count (fit_sec reached?)'
json.dump(out, open(f'{R}/cx_r1.json', 'w'), indent=1)
PY
fi
exit $rc
