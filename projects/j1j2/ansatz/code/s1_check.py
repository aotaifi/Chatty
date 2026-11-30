"""s1_check.py: checks (a)-(c) + extras for the stage-1 guide modes (gfmc_b2.P1Guide mode K/P0/E1/E1n).  usage: s1_check.py POOL_NPZ NCONF OUTJSON
(a) K vs original arm-B code (subprocess s1_check_orig.py) on NCONF pool configs: per-walker E_L (complex lemma E_L and the GFMC d_FN - R), rows (rate, d_FN), 2 Re lnB.
(b) broken E1 (alpha sign flipped) changes E1's guide values.   (c) E1 at alpha = 0 equals P0's guide (sign, log|psi|); E1n at noise 0 equals E1; eta statistics.
extras: E_L[g] from the lemma route vs brute force (explicit g at every neighbour); rows ratio == value ratio."""
import sys, os, json, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grade_hl as GH, gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL
pool, nconf, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tmp = os.environ.get('S1_TMP', '/tmp'); os.makedirs(tmp, exist_ok=True)
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); m = z['beta'] == 1.0; Xall = unpack(z['words'][m]); rng = np.random.default_rng(7)
X = Xall[np.sort(rng.choice(len(Xall), nconf, replace=False))]; np.save(f'{tmp}/s1_conf.npy', X)
res = {}
WCH = int(os.environ.get('S1_WCHUNK', 32))
# ---- (a) K vs original
if not (os.environ.get('S1_REUSE_ORIG') and os.path.exists(f'{tmp}/s1_orig.npz')): subprocess.run([sys.executable, os.path.join(HERE, 's1_check_orig.py'), f'{tmp}/s1_conf.npy', f'{tmp}/s1_orig.npz'], check=True, env=dict(os.environ))
o = np.load(f'{tmp}/s1_orig.npz'); gK, info = GH.build_guide('B0', WCH, mode='K')
v = gK.values(X.astype(np.float64)); rate, d = gK.rows(X)
res['a'] = dict(n=len(X), orig_file=str(o['grade_hl_file']), new_file=GH.__file__,
                max_lnB=float(np.max(np.abs(v['lnB'] - o['lnB']))), max_EL_complex=float(np.max(np.abs(v['EL'] - o['EL_c']))),
                max_rate=float(np.max(np.abs(rate - o['rate']))), max_dFN=float(np.max(np.abs(d - o['dFN']))), max_last_lb=float(np.max(np.abs(gK.last_lb - o['last_lb']))),
                max_EL_walker=float(np.max(np.abs((d - rate.sum(1)) - o['EL_walker']))), scale_EL=float(np.max(np.abs(o['EL_walker']))))
print('(a)', res['a'], flush=True)
# ---- build E1, P0, broken, E1n
Xf = X.astype(np.float64); al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
mk = lambda **kw: G2.P1Guide(p0, kw.pop('alpha', al), E, w, chunk=WCH, **kw)
gE1 = mk(mode='E1'); vE1 = gE1.values(Xf)
gBr = mk(mode='E1', broken='alpha_flip'); vBr = gBr.values(Xf)
res['b'] = dict(max_dlogabs_flipped=float(np.max(np.abs(vBr['logabs'] - vE1['logabs']))), max_dEL=float(np.max(np.abs(vBr['EL'] - vE1['EL']))),
                n_sign_changed=int(np.sum(vBr['sign'] != vE1['sign'])), rms_dlogabs=float(np.sqrt(np.mean((vBr['logabs'] - vE1['logabs']) ** 2))))
print('(b)', res['b'], flush=True)
gE0 = mk(mode='E1', alpha=0.0); vE0 = gE0.values(Xf); gP0 = mk(mode='P0'); vP0 = gP0.values(Xf)
res['c'] = dict(max_dlogabs=float(np.max(np.abs(vE0['logabs'] - vP0['logabs']))), n_sign_diff=int(np.sum(vE0['sign'] != vP0['sign'])), max_dlnB=float(np.max(np.abs(vE0['lnB'] - vP0['lnB']))))
gEn0 = mk(mode='E1n', noise=0.0); vEn0 = gEn0.values(Xf); gEn = mk(mode='E1n', noise=0.14); vEn = gEn.values(Xf); vEn_again = gEn.values(Xf)
res['E1n'] = dict(s0_vs_E1_max_dlogabs=float(np.max(np.abs(vEn0['logabs'] - vE1['logabs']))), s0_vs_E1_max_dEL=float(np.max(np.abs(vEn0['EL'] - vE1['EL']))), s0_n_sign_diff=int(np.sum(vEn0['sign'] != vE1['sign'])),
                  s014_vs_E1_max_dlogabs=float(np.max(np.abs(vEn['logabs'] - vE1['logabs']))), s014_rms_dEL=float(np.sqrt(np.mean((vEn['EL'] - vE1['EL']) ** 2))),
                  revisit_max_diff=float(np.max(np.abs(vEn['logabs'] - vEn_again['logabs']))))
# eta statistics on 1e5 random Sz=0 configurations, and jax vs numpy reference
r2 = np.random.default_rng(11); base = np.array([1] * 32 + [-1] * 32, np.int8); Zr = np.stack([r2.permutation(base) for _ in range(100000)])
wr = G2.words_of(Zr, np); et = G2.eta_of_word(wr, np)
import jax.numpy as jnp
etj = np.asarray(G2.eta_of_word(G2.words_of(jnp.asarray(Zr, jnp.float64), jnp), jnp))
res['eta'] = dict(n=len(Zr), mean=float(et.mean()), var=float(et.var()), se_mean=float(1 / np.sqrt(len(Zr))), skew=float(np.mean(et ** 3)), kurt=float(np.mean(et ** 4)), jax_vs_numpy_max=float(np.max(np.abs(etj - et))),
                  n_unique_words=int(len(np.unique(wr))), hash='eta(z)=BoxMuller(u1=((h1>>11)+1)2^-53,u2=(h2>>11)2^-53), h1=splitmix64(word^0xD1B54A32D192ED03), h2=splitmix64(h1), word=sum_i[z_i>0]2^i')
print('(c)', res['c'], '\nE1n', res['E1n'], '\neta', res['eta'], flush=True)
# ---- extras: brute-force E_L[g] (explicit g at each neighbour from independent lnB evaluations) for the first nb configs
nb = min(24, len(X)); bf = []
for k in range(nb):
    x = X[k].astype(np.float64); lx = np.asarray(PL.logB(p0, x[None]))[0]
    sg = lambda l: 1.0 if (w * np.exp(1j * l.imag)).real >= 0 else -1.0
    gx = sg(lx) * np.exp(lx.real); a = np.nonzero(X[k][gE1.BI] != X[k][gE1.BJ])[0]
    Y = np.repeat(x[None], len(a), 0); q = np.arange(len(a)); Y[q, gE1.BI[a]] = x[gE1.BJ[a]]; Y[q, gE1.BJ[a]] = x[gE1.BI[a]]
    ly = np.asarray(PL.logB(p0, Y)); gy = np.array([sg(l) * np.exp(l.real) for l in ly])
    diag = 0.25 * np.sum(gE1.JB * x[gE1.BI] * x[gE1.BJ]); bf.append(diag + np.sum(0.5 * gE1.JB[a] * gy / gx))
res['brute_EL_g'] = dict(n=nb, max_abs_diff=float(np.max(np.abs(np.array(bf) - vE1['EL'][:nb]))), scale=float(np.max(np.abs(bf))))
# rows ratio == value ratio, E1 and E1n, first 6 configs
cons = {}
for nm, gg in (('E1', gE1), ('E1n', gEn), ('P0', gP0)):
    Xs = X[:6]; rate, d = gg.rows(Xs); anti = Xs[:, gg.BI] != Xs[:, gg.BJ]; wi, bi = np.nonzero(anti)
    Y = Xs[wi].astype(np.float64).copy(); q = np.arange(len(wi)); Y[q, gg.BI[bi]] = Xs[wi, gg.BJ[bi]]; Y[q, gg.BJ[bi]] = Xs[wi, gg.BI[bi]]
    vx = gg.values(Xs.astype(np.float64)); vy = gg.values(Y); rr = vy['sign'] * vx['sign'][wi] * np.exp(vy['logabs'] - vx['logabs'][wi])
    rate2, d2 = gg.finish(Xs, anti, wi, bi, rr); cons[nm] = dict(max_rate=float(np.max(np.abs(rate - rate2))), max_dFN=float(np.max(np.abs(d - d2))))
res['rows_vs_values'] = cons
print('brute', res['brute_EL_g'], '\nrows_vs_values', cons, flush=True)
json.dump(res, open(outj, 'w'), indent=1); print('wrote', outj)
