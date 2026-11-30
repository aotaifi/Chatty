"""s1pp_spec.py: spec of the S1_PP fit = the R1' recipe on the rb8_prod base (b2_prep.r1_spec + resolve_lam) with the S1_PP pool.  usage: s1pp_spec.py POOLDIR OUT_SPEC.json [--pool_path P] [--tag test]
Choices (registered by the lead, NOT mine; changing them is a design decision): warm start = R1''s 'old rule' P_2 = P_1 + 0.03 rms(f) noise, |lam P_2/P_1| pool-median 0.05 (lam real); proj 'translations' (the rb8_prod structure: 64 translations x flip = 128 images);
row weights = S1's W (fn_weights, one group; fit via s1pp_fit.py), B 8208, 1500 steps, tau 0.05 -> 0.01 (flat 0.02), tail average of iterates 600..1350 + final (theta_tail.npy = the S1_PP network); fit_sec = 1.3 x (1500 x 4.1 s/step measured for R1 translations on an H100, PLAN_pfaffian.md l.2355) = 8000 s."""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
jax.config.update('jax_enable_x64', True)
import b2_prep as B2

ap = argparse.ArgumentParser(); ap.add_argument('pooldir'); ap.add_argument('out'); ap.add_argument('--pool_path', default=''); ap.add_argument('--fit_sec', type=float, default=8000.0)
ap.add_argument('--over', default='{}'); a = ap.parse_args()
pj = f'{a.pooldir}/pool.npz'; psha = open(pj + '.sha256').read().split()[0]; s = json.load(open(f'{a.pooldir}/pool_summary.json')); assert s['pool_sha256'] == psha and s['K'] == 2
over = dict(p2_sigma_rel=0.03, p2_lam_median_target=0.05, proj='translations', fit_sec=a.fit_sec); over.update(json.loads(a.over))
sp = B2.r1_spec(a.pool_path or pj, psha, warm_npz=B2.PROD8, code_dir=HERE, **over)
sp = B2.resolve_lam(dict(sp, warm_npz=B2.PROD8), pj); sp['warm_npz'] = B2.PROD8
import hashlib
sp.update(s1pp_fit_sha256=hashlib.sha256(open(os.path.join(HERE, 's1pp_fit.py'), 'rb').read()).hexdigest(), warm_npz_sha256=B2.PROD8_SHA, pool_summary_decs=s['decs_rel'], kind='S1_PP fit (R1 prime recipe, rb8_prod base, exact c1-only target)')
json.dump(sp, open(a.out, 'w'), indent=1); print('spec', a.out, 'lam_init', sp['lambda_init_re'], 'p2_logratio_median', sp.get('p2_logratio_median'), 'decs', s['decs_rel'], 'max_steps', sp['max_steps'], 'fit_sec', sp['fit_sec'])
