"""s1pp_ho_gate.py RUNDIR [--n 30000] [--theta file] : S1-style fit gate of S1_PP (s1_fit.py's GATE_S1): held-out FN-weighted rms of  e = (ln|B_theta| - ln|B_0|) - c - c1  against the r = 0 baseline (rms of c1, same weights, same const rule).
Weights = S1's W_ho (pool 'W_ho'; the held-out rows of the S1 targets, ho flags identical to S1's).  c = the W-weighted mean of (ln|B_theta| - ln|B_0| - c1) (normalisation is free for the guide; baseline uses c = W-mean of -c1 likewise).
Estimator: n rows drawn i.i.d. from W_ho (unbiased for the weighted mean square; bootstrap error).  ln|B_theta| from pool_fit.make_model8 (proj from the spec).  Default theta = RUNDIR/round_1/theta_tail.npy; spec RUNDIR/spec.json; pool = spec['pool'] (or --pool).
Prints GATE_S1PP ... ratio = rms/baseline (S1's gate: lin_s1 target ratio 0.10-0.30 predicted); exit 0 when finite and ratio < 0.99 (better than r = 0), else 1.  lam = 0 theta gives ratio 1 (known case)."""
import sys, os, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
jax.config.update('jax_enable_x64', True)
import pool_fit as PF
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--n', type=int, default=30000); ap.add_argument('--theta', default=''); ap.add_argument('--pool', default=''); ap.add_argument('--spec', default='')
a = ap.parse_args()
sp = json.load(open(a.spec or f'{a.run}/spec.json')); z = np.load(a.pool or sp['pool']); th = np.load(a.theta or f'{a.run}/round_1/theta_tail.npy')
W = np.asarray(z['W_ho']); rng = np.random.default_rng(11); i = rng.choice(len(W), a.n, p=W / W.sum()); mdl = PF.make_model8(sp)
x = np.asarray(z['x'][i], np.uint64); lB0 = np.asarray(z['lnB_x'][i]); c1 = np.asarray(z['lnT_x'][i]) - lB0
lA = np.concatenate([np.asarray(mdl['fwd_j'](th, x[j:j + 4096])) for j in range(0, a.n, 4096)])
r = lA - lB0 - c1; e = r - r.mean(); b = -c1 - (-c1).mean()
rms = float(np.sqrt(np.mean(e ** 2))); base = float(np.sqrt(np.mean(b ** 2))); bs = np.random.default_rng(3); rat = []
for _ in range(200):
    k = bs.integers(0, a.n, a.n); rat.append(np.sqrt(np.mean(e[k] ** 2) / np.mean(b[k] ** 2)))
ok = bool(np.isfinite(rms) and rms < 0.99 * base)
print(f'GATE_S1PP rms_w_ho={rms:.6f} baseline_r0={base:.6f} ratio={rms / base:.4f} +- {np.std(rat):.4f} n={a.n} c_opt={-r.mean():.4f} theta={os.path.basename(a.theta or "theta_tail.npy")} {"OK" if ok else "CHECK"}')
sys.exit(0 if ok else 1)
