"""s1_known_case.py: KNOWN CASE for the S1 class (ratnet 'lse_lin', FIX D) at 8x8, CPU float64.
Hand-set weights (c_0 = H_b sgn_b, d_0 = 1, b_0 = -E + 1/alpha) give alpha LIN_S sinh(z_0) = 1 + alpha (E_L - E); l_model = ln|alpha LIN_S sinh z_0| must equal the stored target c1 (written by s1_targets.py
from the lemma directly, a separate code path: c1_from_inputs) to <= 1e-8 on every row.  BROKEN: rho capped at 20 inside the linear sum (the fix-D-less class) -> misses on rows with max rho >= 20.
Second broken: s(x)s(y_b) signs shuffled across rows (inputs wrong) -> must miss O(1).
usage: JAX_PLATFORMS=cpu python s1_known_case.py ROWSDIR OUT.json   (ROWSDIR from s1_targets.py --known10k)"""
import os, sys, json
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S, jax, jax.numpy as jnp
R = sys.argv[1]; alpha, E, w = S.load_consts()
lr = np.load(f'{R}/lr.npy'); sg = np.load(f'{R}/sg.npy'); c1 = np.load(f'{R}/c1.npy'); words = np.load(f'{R}/words.npy'); n = len(c1)
X = S.unpack_words(words).astype(np.float64)
model = S.RatNet8(zero_out=False, dt=jnp.float64); th, _ = S.init_flat(model, 1); hp = S.hand_lin_params(model, th, E, alpha)
brk = S.RatNet8(zero_out=False, dt=jnp.float64, lin_rho_cap=20.0)
def l_model(m, lr_, sg_):
    out = []
    for i in range(0, n, 500):
        F = S.features(jnp.asarray(lr_[i:i + 500]), jnp.asarray(sg_[i:i + 500]), jnp.asarray(X[i:i + 500]), jnp.float64)
        Z = np.asarray(m.apply({'params': hp}, F, ret='Z')); out.append(np.log(np.maximum(np.abs(alpha * S.LIN_S * np.sinh(Z[:, 0])), np.exp(-60.0))))
    return np.concatenate(out)
maxrho = np.exp(lr).max(1) * (sg != 0).any(1); big = maxrho >= 20
lm = l_model(model, lr, sg); lb = l_model(brk, lr, sg); perm = np.random.default_rng(3).permutation(n); ls = l_model(model, lr, sg[perm])
ok = np.abs(c1) < 50
res = dict(rows=int(n), E=E, alpha=alpha, hand_set_max_abs=float(np.abs(lm - c1)[ok].max()), hand_set_median_abs=float(np.median(np.abs(lm - c1))), min_abs_u=float(np.exp(c1).min()),
           rows_max_rho_ge_20=int(big.sum()), broken_cap20_max_abs=float(np.abs(lb - c1).max()), broken_cap20_rows_miss_gt_1em8=int((np.abs(lb - c1) > 1e-8).sum()),
           broken_cap20_rows_miss_gt_0p1=int((np.abs(lb - c1) > 0.1).sum()), broken_cap20_rows_miss_gt_1em8_among_big=int(((np.abs(lb - c1) > 1e-8) & big).sum()),
           broken_cap20_rows_miss_gt_1em8_among_small=int(((np.abs(lb - c1) > 1e-8) & ~big).sum()), broken_shuffled_sign_max_abs=float(np.abs(ls - c1).max()), broken_shuffled_sign_median_abs=float(np.median(np.abs(ls - c1))),
           max_rho=float(maxrho.max()), n_nonfinite_c1=int((~np.isfinite(c1)).sum()))
res['PASS'] = bool(res['hand_set_max_abs'] <= 1e-8 and res['broken_cap20_rows_miss_gt_0p1'] > 0 and res['rows_max_rho_ge_20'] > 0 and res['broken_shuffled_sign_median_abs'] > 0.01)
json.dump(res, open(sys.argv[2], 'w'), indent=1); print('S1_KNOWN_CASE', json.dumps(res))
