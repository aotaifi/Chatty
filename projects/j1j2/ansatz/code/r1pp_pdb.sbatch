#!/bin/bash
#SBATCH --job-name=pf_r1pp
#SBATCH --account=hpc-prf-ppdmrg
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
# R1'' fit: Paderborn H100, default QoS (no --qos).  Copy of r1prime_pdb.sbatch; changes: code dir codeR1PP (trustr/), spec spec_r1pp.json, the trust-region summary in cx_r1.json.
# R1' measured 7.6 s/step (4255548); R1'' adds the penalty re-solve, one extra forward of the batch per step, the probe every 10 steps and the ln|B_theta0| precompute (sizing: launch_r1pp_pdb.sh / ANALYSIS_BRIEF.md).
# The precompute array tr_lnB0.npz (51 MB) is written to RUN/round_1 on Paderborn scratch; the watcher's pull (--max-size=3M) does not copy it to /project.
# usage: r1pp_pdb.sbatch RUN     runs  codeR1PP/b2_prep.py fit RUN/round_1 RUN/spec_r1pp.json
set -uo pipefail
RUN=$1
B=/scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6
export XLA_FLAGS="--xla_gpu_autotune_level=0" XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
PY=/scratch/hpc-prf-ppdmrg/hpcalot/venv_jax_0.8.2/bin/python
{ echo "job_id=${SLURM_JOB_ID}"; echo "host=$(hostname)"; echo "started=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; (cd $B/codeR1PP && sha256sum *.py); } >> "$RUN/run_metadata.txt"
cd $B/codeR1PP
$PY -u b2_prep.py fit "$RUN/round_1" "$RUN/spec_r1pp.json"; rc=$?
echo "b2_prep_fit_exit=$rc finished=$(date -Is)" >> "$RUN/run_metadata.txt"
if [ $rc = 0 ]; then
  $PY - "$RUN" <<'PY'
import json, sys
R = sys.argv[1]; d = json.load(open(f'{R}/round_1/pool_fit.json')); f = d['fit']; t = d.get('tr', {})
ok = bool(d.get('done')) and f['steps'] == d['spec']['max_steps'] and not d.get('stop') and d['spec'].get('tr_tau') == 0.5 and d['spec'].get('tr_logbound') is True and bool(t)
h = f['hist']
out = dict(driver="b2_prep.py fit (trustr pool_fit.py arm pp8, tr_tau 0.5), R1'' Paderborn", done=ok, fit=dict(steps=f['steps'], median_sec_per_step=f['median_sec_per_step'], acceptance_all=f['acceptance_all'],
           L_ho_step0=f['curve'][0]['L_ho'], L_ho_final=f['L_ho_final'], saved_steps=f['saved_steps'], theta_bar_sha256=f['theta_bar_sha256'], theta_tail=d.get('theta_tail')),
           tr=dict(tau=t.get('tau'), mu_fac=t.get('mu_fac'), logbound=t.get('logbound'), backtrack=t.get('backtrack'), steps_backtracked=sum(x.get('tr_bt', 0) > 0 for x in h), lnB0_sec=t.get('lnB0_sec'), steps_penalty_active=sum(x['tr_nV_pred0'] > 0 for x in h), steps_tr_violate=sum(x['verdict'] == 'tr_violate' for x in h),
                   max_batch_cand_m=max(x['tr_cand_max_m'] for x in h), probe_final=t.get('probe_final')))
if not ok: out['stop'] = 'pool_fit not done, wrong step count (fit_sec reached?) or no trust-region record'
json.dump(out, open(f'{R}/cx_r1.json', 'w'), indent=1)
PY
fi
exit $rc
