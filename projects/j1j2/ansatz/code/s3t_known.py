"""s3t_known.py OUTDIR --code GRADE_CODE_DIR --params B0.npz --consts consts_alpha0.json --theta theta_best.npy --walkers100 walkers100.npy --crows c_rows.npz
Known cases of the T1 grade (stored copy of round 1 at 8x8, poor start; TGuide at alpha = 0 times the fitted d-net):
  b  : guide value of the fitted theta vs BROKEN thetas (output layer zeroed; output layer kernel permuted) on 100 walker rows (block-end walkers of P0_0, last block):
       T = 1 + d at the rows and walker E_L.  PASS if the zeroed theta gives T == 1 exactly (so it differs from theta_best) and the permuted theta differs from theta_best (max |dT| > 1e-3),
       while theta_best itself differs from T == 1 on the rows (max |d| > 1e-3).
  c  : NetD(theta_best) (s3_lib, S1Copy/RatNet8 f32) on stored pool inputs (fit_r1/inputs lr, sg, words; rows sub450k idx order) vs fit_r1/out/d_all.npy (what the fit trained and wrote):
       2000 random rows, PASS if max |dNetD - d_all| <= 1e-5 ; broken: theta_best with output kernel permuted must NOT reproduce d_all (max diff > 1e-3).
Writes OUTDIR/known_bc.json and prints KNOWN_BC PASS|FAIL."""
import os, sys, json, argparse, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--code', required=True); ap.add_argument('--params', required=True); ap.add_argument('--consts', required=True)
ap.add_argument('--theta', required=True); ap.add_argument('--walkers100', required=True); ap.add_argument('--crows', required=True); ap.add_argument('--n', type=int, default=100)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); sys.path.insert(0, a.code)
import jax; jax.config.update('jax_enable_x64', True); import jax.numpy as jnp
import s3_lib as L, s1_8x8_lib as S1L
print('device', jax.devices(), flush=True)
base = L.Base(a.params, a.consts); th = np.load(a.theta).astype(np.float32)
tree, _ = L.theta_tree(th); ko = L.out_layer_name(tree)
def with_out(fn):
    t = dict(tree); o = dict(t[ko]); fn(o); t[ko] = o; return L.flat_of(t)
th_zero = with_out(lambda o: o.update(kernel=jnp.zeros_like(o['kernel']), bias=jnp.zeros_like(o['bias'])))
rng = np.random.default_rng(5); K = np.asarray(tree[ko]['kernel'])
th_perm = with_out(lambda o: o.update(kernel=jnp.asarray(rng.permutation(K.ravel()).reshape(K.shape).astype(np.float32))))
res = dict(out_layer=ko, kernel_shape=list(K.shape), theta_sha=L.sha(a.theta))
# ---- b: guide values on walker rows
X = np.load(a.walkers100).astype(np.int8); assert X.shape == (a.n, 64) and set(np.unique(X)) <= {-1, 1}
vals = {}
for name, t in (('theta_best', th), ('zero_out', th_zero), ('perm_out', th_perm)):
    p = f'{a.out}/theta_{name}.npy'; np.save(p, t)
    g, _ = L.make_guide('T', base, thetas=[p], wchunk=256, ratios='twoswap', eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11, rec=True)
    el = L.el_of_guide(g, X); T = np.asarray(g._T[:a.n], np.float64).copy(); vals[name] = dict(T=T, EL=np.asarray(el, np.float64))
    print(name, 'T min/max', T.min(), T.max(), 'EL mean', float(np.mean(el)), flush=True)
d_best = vals['theta_best']['T'] - 1.0
res['b'] = dict(n=a.n, max_abs_d_best=float(np.max(np.abs(d_best))), rms_d_best=float(np.sqrt(np.mean(d_best ** 2))),
                max_abs_T_zero_minus_1=float(np.max(np.abs(vals['zero_out']['T'] - 1.0))),
                max_dT_best_vs_zero=float(np.max(np.abs(vals['theta_best']['T'] - vals['zero_out']['T']))),
                max_dT_best_vs_perm=float(np.max(np.abs(vals['theta_best']['T'] - vals['perm_out']['T']))),
                max_dlnabsT_best_vs_perm=float(np.max(np.abs(np.log(np.abs(vals['theta_best']['T'])) - np.log(np.abs(vals['perm_out']['T']))))),
                max_dEL_best_vs_zero=float(np.max(np.abs(vals['theta_best']['EL'] - vals['zero_out']['EL']))), max_dEL_best_vs_perm=float(np.max(np.abs(vals['theta_best']['EL'] - vals['perm_out']['EL']))))
okb = res['b']['max_abs_T_zero_minus_1'] == 0.0 and res['b']['max_dT_best_vs_zero'] > 1e-3 and res['b']['max_dT_best_vs_perm'] > 1e-3 and res['b']['max_abs_d_best'] > 1e-3
# ---- c: NetD vs fit's own d_all on stored pool inputs
C = np.load(a.crows); lr, sg, wd, dref = C['lr'], C['sg'], C['words'], C['d_all'].astype(np.float64); rows = np.arange(len(dref))
Z = np.asarray(S1L.bits_pm(jnp.asarray(wd)))
dn = L.NetD(base, a.theta).net.r_from_inputs(Z, lr, sg); dnp = L.NetD(base, f'{a.out}/theta_perm_out.npy').net.r_from_inputs(Z, lr, sg)
res['c'] = dict(n=len(rows), max_abs_diff=float(np.max(np.abs(dn - dref))), rms_d_all=float(np.sqrt(np.mean(dref ** 2))), broken_perm_max_abs_diff=float(np.max(np.abs(dnp - dref))))
okc = res['c']['max_abs_diff'] <= 1e-5 and res['c']['broken_perm_max_abs_diff'] > 1e-3
res['pass'] = bool(okb and okc); json.dump(res, open(f'{a.out}/known_bc.json', 'w'), indent=1)
print(json.dumps(res['b'])); print(json.dumps(res['c']))
print('KNOWN_BC', 'PASS' if res['pass'] else 'FAIL', f'b {okb} c {okc}')
