"""kA1.py: point-group A1 weight of K (rb8_prod params_final: RBM x PP, projected on translations x spin flip only), on K's held-out Born rows.
K is a k = 0, spin-flip-even state but carries no point-group projection, so any fully symmetric (1024-image) sum S has
  |<K|S>|^2 / (<K|K><S|S>) <= <K|P_A1|K>/<K|K> = w_A1,   P_A1 = (1/8) sum_{p in C4v} p  (on the k = 0 sector),
i.e. infidelity >= 1 - w_A1 for every T.  Estimator on K's Born rows: w_A1 = E_K[ (1/8) sum_p K(p x)/K(x) ] (real part), bootstrap over chains.
Known case: p = identity gives ratio 1 exactly and log K(x) reproduces eval_K.npz lnB_K.  Broken version: the same estimator with the
pure PP (no RBM, no projection) in place of K, compared with ppsum8lib's direct 1024-image character test (test8.py: the PP is not C4v-symmetric).
usage: python kA1.py OUTJSON [nrows]   (jax venv)"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import rbmpp_lib as RB

INP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs'
KP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/K_params_final.npz'
out = sys.argv[1]; nr = int(sys.argv[2]) if len(sys.argv) > 2 else 6400
T0 = time.time(); P = lambda m: print(f'{time.strftime("%H:%M:%S")} {time.time() - T0:6.0f}s PROGRESS {m}', flush=True)
e = np.load(f'{INP}/eval_K.npz'); ch = e['chain']
held = np.where(ch % 5 >= 3)[0]
rows = np.sort(np.random.default_rng(21).choice(held, nr, replace=False))
X = (((e['words'][rows].astype(np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)
lat = RB.Lattice(8, 0.5, 'translations')
G = np.asarray(lat.G); PTS = G[:8]                      # translation 0, the 8 point operations (rbmpp order)


def load(path, rbm):
    z = np.load(path, allow_pickle=True)
    return {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}


fK = RB.make_fns(lat, use_rbm=True)
logpsi = fK['logpsi']
pK = load(KP, True)
lpK = jax.jit(jax.vmap(lambda s: logpsi(pK, s)))
res = dict(nrows=nr, K=KP)
B = 64
l0 = np.concatenate([np.asarray(lpK(jnp.asarray(X[a:a + B]))) for a in range(0, nr, B)])
res['logK_vs_stored_re'] = float(np.max(np.abs(l0.real - e['lnB_K'][rows].real)))
res['logK_vs_stored_sign'] = int(np.sum(np.sign(np.cos(l0.imag)) != np.sign(np.cos(e['lnB_K'][rows].imag))))
P(f'log K reproduces stored: re {res["logK_vs_stored_re"]:.2e}, sign mismatches {res["logK_vs_stored_sign"]}')
r = np.zeros((8, nr))
for k in range(8):
    Xp = X[:, PTS[k]]
    lk = np.concatenate([np.asarray(lpK(jnp.asarray(Xp[a:a + B]))) for a in range(0, nr, B)])
    r[k] = np.real(np.exp(lk - l0)); P(f'point op {k}: mean ratio {r[k].mean():.6f}')
res['identity_ratio_maxdev'] = float(np.max(np.abs(r[0] - 1)))
a = r.mean(0)
chr_ = ch[rows]; u = np.unique(chr_); grp = [np.where(chr_ == q)[0] for q in u]; rng = np.random.default_rng(5)
bs = [a[np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))])].mean() for _ in range(200)]
res['w_A1'] = float(a.mean()); res['w_A1_err'] = float(np.std(bs)); res['one_minus_w_A1'] = 1 - res['w_A1']
res['per_op_mean'] = r.mean(1).tolist()
# broken version: pure PP (no RBM, no projection) -> its A1 weight on K's rows is far from 1 if the estimator sees asymmetry
latN = RB.Lattice(8, 0.5, 'none'); fP = RB.make_fns(latN, use_rbm=False); lpf = fP['logpsi']
z = np.load(f'{INP}/pp_params_final.npz'); pP = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
lpP = jax.jit(jax.vmap(lambda s: lpf(pP, s)))
m = min(nr, 640); q0 = np.asarray(lpP(jnp.asarray(X[:m])))
res['pp_vs_stored'] = float(np.max(np.abs(q0.real - e['lnB_PP'][rows[:m]].real)))
rp = np.array([np.real(np.exp(np.asarray(lpP(jnp.asarray(X[:m, PTS[k]]))) - q0)) for k in range(8)])
res['pp_point_ratio_spread'] = float(np.max(np.abs(rp - 1)))
res['sec'] = time.time() - T0
ok = res['logK_vs_stored_re'] < 1e-8 and res['logK_vs_stored_sign'] == 0 and res['identity_ratio_maxdev'] < 1e-10 and res['pp_point_ratio_spread'] > 1e-3
res['PASS'] = bool(ok)
json.dump(res, open(out, 'w'), indent=1)
P(f'w_A1 {res["w_A1"]:.6f} +- {res["w_A1_err"]:.6f}; KA1 ' + ('PASS' if ok else 'FAIL'))
