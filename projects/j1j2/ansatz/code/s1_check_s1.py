"""s1_check_s1.py: known cases for gfmc_b2.P1Guide mode 'S1' (8x8 stage 1, arm S1).  usage: s1_check_s1.py POOL_NPZ NCONF THETA OUTJSON
(a) theta with the head zeroed (last Dense kernel+bias = 0, so r == 0 exactly)  -> mode S1 reproduces mode P0: rows (rate, d_FN), guide values (logabs, sign), on NCONF configs.   BROKEN: the trained theta (r != 0) must differ from P0.
(b) hand-set exact weights (s1_known_case: c_0 = H_b sgn_b, d_0 = 1, b_0 = -E + 1/alpha, float64; r = ln|alpha LIN_S sinh z_0|) -> mode S1 reproduces mode E1's guide ratios (rows) and values.   BROKEN: hand-set with alpha -> -alpha must differ.
(c) the trained theta: max |d log psi| against P0 (= max |r|) and against E1 (= max |r - ln|u||) on the same configs, and in the rows ratios.
Also: S1's rows ratio == value ratio (psi(y)/psi(x) from values()), n_rows/n_calls bookkeeping."""
import sys, os, json, types, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grade_hl as GH, gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL, s1_8x8_lib as S1L
import jax.numpy as jnp
pool, nconf, theta, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
tmp = os.environ.get('S1_TMP', '/scratch/a/A.Otaifi/tmp'); os.makedirs(tmp, exist_ok=True)
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); m = z['beta'] == 1.0; Xall = unpack(z['words'][m]); rng = np.random.default_rng(7)
X = Xall[np.sort(rng.choice(len(Xall), nconf, replace=False))]; Xf = X.astype(np.float64)
WCH = int(os.environ.get('S1_WCHUNK', 32)); al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
mk = lambda **kw: G2.P1Guide(p0, kw.pop('alpha', al), E, w, chunk=WCH, **kw)
# zero-head theta
mdl = S1L.RatNet8(dt=jnp.float32); flat, unravel = S1L.init_flat(mdl, 0); th = np.load(theta).astype(np.float32).reshape(-1); assert th.size == flat.size
tree = unravel(jnp.asarray(th)); lastk = [k for k, v in tree.items() if isinstance(v, dict) and 'kernel' in v and v['kernel'].shape[-1] == 1]; assert len(lastk) == 1, lastk
tree[lastk[0]] = {'kernel': jnp.zeros_like(tree[lastk[0]]['kernel']), 'bias': jnp.zeros_like(tree[lastk[0]]['bias'])}
from jax.flatten_util import ravel_pytree
th0 = np.asarray(ravel_pytree(tree)[0], np.float32); np.save(f'{tmp}/theta_zero_head.npy', th0)
def cmp_rows(g1, g2, X):
    r1, d1 = g1.rows(X); r2, d2 = g2.rows(X); nz = (r1 != 0) | (r2 != 0)
    with np.errstate(divide='ignore', invalid='ignore'): rel = np.where(nz, np.abs(r1 - r2) / np.maximum(np.abs(r2), 1e-300), 0.0)
    return dict(max_abs_rate=float(np.abs(r1 - r2).max()), max_rel_rate=float(rel.max()), max_abs_dFN=float(np.abs(d1 - d2).max()), max_rel_dFN=float(np.max(np.abs(d1 - d2) / np.abs(d2))),
                nonzero_zero_pattern_equal=bool(np.array_equal(r1 != 0, r2 != 0)), n_rate_entries=int(nz.sum()))
def cmp_vals(g1, g2):
    a = g1.values(Xf); b = g2.values(Xf); return dict(max_dlogabs=float(np.abs(a['logabs'] - b['logabs']).max()), n_sign_diff=int((a['sign'] != b['sign']).sum()))
res = dict(pool=pool, n=int(nconf), theta=theta, theta_sha256=GH.sha(theta), E=E, alpha=al)
gP0 = mk(mode='P0'); gE1 = mk(mode='E1')
# ---- (a)
gS0 = mk(mode='S1', s1_theta=f'{tmp}/theta_zero_head.npy')
res['a'] = dict(rows=cmp_rows(gS0, gP0, X), values=cmp_vals(gS0, gP0), max_abs_r=float(np.abs(gS0.values(Xf)['r']).max()))
gST = mk(mode='S1', s1_theta=theta); v_st = gST.values(Xf); v_p0 = gP0.values(Xf); v_e1 = gE1.values(Xf)
res['a']['broken_trained_theta_vs_P0'] = dict(rows=cmp_rows(gST, gP0, X), values=cmp_vals(gST, gP0))
print('(a)', json.dumps(res['a']), flush=True)
# ---- (b) hand-set exact weights, float64
mh = S1L.RatNet8(zero_out=False, dt=jnp.float64); thh, _ = S1L.init_flat(mh, 1)
def make_hand(alpha_use):
    hp = S1L.hand_lin_params(mh, thh, E, alpha_use); s1 = S1L.S1Copy(theta, params=p0)
    def r_from_inputs(self, Xp, lr, sg):
        out = []
        for i in range(0, len(Xp), 500):
            F = S1L.features(jnp.asarray(lr[i:i + 500]), jnp.asarray(sg[i:i + 500]), jnp.asarray(Xp[i:i + 500]), jnp.float64)
            Zk = np.asarray(mh.apply({'params': hp}, F, ret='Z')); out.append(np.log(np.maximum(np.abs(alpha_use * S1L.LIN_S * np.sinh(Zk[:, 0])), np.exp(-60.0))))
        return np.concatenate(out)
    s1.r_from_inputs = types.MethodType(r_from_inputs, s1); return s1
gSH = mk(mode='S1', s1=make_hand(al)); gSHb = mk(mode='S1', s1=make_hand(-al))
res['b'] = dict(rows=cmp_rows(gSH, gE1, X), values=cmp_vals(gSH, gE1), max_abs_r_minus_lnu=float(np.abs(gSH.values(Xf)['r'] - np.log(np.abs(1 + al * (v_e1['EL'] - E)))).max()),
                broken_alpha_flipped_hand_weights=dict(rows=cmp_rows(gSHb, gE1, X), values=cmp_vals(gSHb, gE1)))
print('(b)', json.dumps(res['b']), flush=True)
# ---- (c)
lnu = np.log(np.abs(1 + al * (v_e1['EL'] - E))); r = v_st['r']
res['c'] = dict(max_abs_r_vs_P0=float(np.abs(v_st['logabs'] - v_p0['logabs']).max()), rms_r=float(np.sqrt(np.mean(r ** 2))), max_abs_r_minus_lnu_vs_E1=float(np.abs(v_st['logabs'] - v_e1['logabs']).max()),
                rms_r_minus_lnu=float(np.sqrt(np.mean((r - lnu) ** 2))), rms_lnu=float(np.sqrt(np.mean(lnu ** 2))), n_sign_diff_P0=int((v_st['sign'] != v_p0['sign']).sum()), n_sign_diff_E1=int((v_st['sign'] != v_e1['sign']).sum()),
                rows_vs_P0=cmp_rows(gST, gP0, X), rows_vs_E1=cmp_rows(gST, gE1, X))
# rows ratio == value ratio (S1 trained)
rate, dfn = gST.rows(X); anti = X[:, gST.BI] != X[:, gST.BJ]; wi, bi = np.nonzero(anti); Y = Xf[wi].copy(); q = np.arange(len(wi)); Y[q, gST.BI[bi]] = Xf[wi, gST.BJ[bi]]; Y[q, gST.BJ[bi]] = Xf[wi, gST.BI[bi]]
vy = gST.values(Y); psi = lambda v: v['sign'] * np.exp(v['logabs'] - v_st['logabs'].max()); ratio = psi(vy) / psi(v_st)[wi]
res['rows_eq_value_ratio'] = float(np.max(np.abs(rate[wi, bi] / gST.lat.HW[bi] - ratio) / np.abs(ratio)))
res['stats'] = gST.stats(); res['PASS'] = bool(res['a']['rows']['max_rel_rate'] <= 1e-12 and res['a']['rows']['max_rel_dFN'] <= 1e-12 and res['b']['rows']['max_rel_rate'] <= 1e-9 and res['b']['rows']['max_rel_dFN'] <= 1e-9
    and res['a']['broken_trained_theta_vs_P0']['rows']['max_rel_rate'] > 1e-6 and res['b']['broken_alpha_flipped_hand_weights']['rows']['max_rel_rate'] > 1e-6)
json.dump(res, open(outj, 'w'), indent=1); print('(c)', json.dumps(res['c'])); print('S1_CHECK PASS', res['PASS'], 'rows_eq_value_ratio', res['rows_eq_value_ratio'])
