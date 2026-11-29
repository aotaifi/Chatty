"""rangelimit_tangent_retry.py: RUNG 2b RETRY (STORAGE_PROBLEM.md). Same target, head, images and Q-bond handling as rangelimit_tangent.py;
init scales 0.3 and 1.0 (b, W uniform in [-scale, scale]), M in {16, 32}, seeds 0-2; PRIMARY = held-out share.
usage: python3 rangelimit_tangent_retry.py RL_DIR OUTDIR [smoke]
Sample (per orbit, no duplicates after aggregation): decades d = clip(floor(log10(p/p_max)), -12, 0) >= -3 taken EXHAUSTIVELY with exact weight
omega_x = n_x p_x^2; decade -4: K4 draws with replacement prop. to n p^2; decades <= -5: FLOOR draws each, likewise; a drawn orbit gets
omega = W_d * (draw count) / k_d. NOTE: the n p^2 measure itself has Kish size 1 / sum_x (n p^2)^2 = 2281 orbits, so the L2 ESS cannot exceed
~2281 whatever the sample (target 20 P not reachable); reported.
Split: each sampled orbit gets a random group 0-3 (all its weight stays in its group). Fit half = {0, 1}, held-out half = {2, 3}.
Ridge chosen by the fit half alone: fit on group 0, validate on group 1, best lam; then fit on {0, 1} with that lam, share on {2, 3}.
Share on a set T = 1 - |u - J c|_T^2 / |u|_T^2. Q: an edge belongs to the group of its row x (neighbours y enter with exact u_y, J(y)).
Break tests on the held-out metric: xi (iid normal per orbit) -> ~0; r_theta at another init (seed + 1000, same scale) -> ~1."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
RL, OUT = sys.argv[1], sys.argv[2]; SMOKE = len(sys.argv) > 3; os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
L_CLIP = 4.88; K4 = 2000 if SMOKE else 50000; FLOOR = 100 if SMOKE else 1000; EXH = -2 if SMOKE else -3
MS = [16] if SMOKE else [int(v) for v in os.environ.get('RT_MS', '16,32').split(',')]; SCALES = [0.3] if SMOKE else [float(v) for v in os.environ.get('RT_SCALES', '0.3,1.0').split(',')]; SEEDS = [0] if SMOKE else [0, 1, 2]
LAMS = [10.0 ** k for k in range(-12, 1)]
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n)
reps = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz')['reps']; assert len(reps) == D
p = np.load(f'{RL}/p.npy'); rs = np.load(f'{RL}/rstar.npy'); m = json.load(open(f'{RL}/rangelimit_A.json'))['m']
u_all = np.clip(rs - m, -L_CLIP, L_CLIP); w_all = n * p * p; assert abs(w_all.sum() - 1) < 1e-9
res = dict(host=os.uname().nodename, RL=RL, L=L_CLIP, m=m, K4=K4, FLOOR=FLOOR, exhaustive_from_decade=EXH, lams=LAMS, smoke=SMOKE,
           kish_measure=float(1 / (w_all ** 2).sum()))
TAG = os.environ.get('RT_TAG', ''); RJ = f'{OUT}/tangent_retry{TAG}.json'; res['MS'] = MS; res['SCALES'] = SCALES
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ, 'w'), indent=1, default=float)
# --- images, as rangelimit_tangent.py (checked equal to c2l_rbmpp_lib there and here)
Lsz = 6; N = 36
def site(x, y): return (x % Lsz) + Lsz * (y % Lsz)
def pm(f):
    q = np.empty(N, np.int64)
    for y in range(Lsz):
        for x in range(Lsz): xx, yy = f(x, y); q[site(x, y)] = site(xx, yy)
    return q
c4 = pm(lambda x, y: (-y, x)); sx = pm(lambda x, y: (-x, y)); r_ = np.arange(N); pts = []
for k in range(4):
    for refl in (False, True):
        q = r_.copy()
        for _ in range(k): q = c4[q]
        if refl: q = sx[q]
        pts.append(q)
G = np.array([pm(lambda x, y, tx=tx, ty=ty: (x + tx, y + ty))[q] for ty in range(Lsz) for tx in range(Lsz) for q in pts])
P_ = np.concatenate([G[8 * t + k][None] for t in range(N) for k in (0, 2)])
IMG = np.concatenate([P_, P_]); FL = np.concatenate([np.ones(len(P_)), -np.ones(len(P_))]); NI = len(IMG); assert NI == 144
import c2l_rbmpp_lib as RLB
lat = RLB.Lattice(6, proj='simple'); assert np.array_equal(np.asarray(lat.IMG), IMG) and np.array_equal(np.asarray(lat.FL), FL)
IMGj = jnp.asarray(IMG); FLj = jnp.asarray(FL)
@jax.jit
def _head(X, b, W):
    Z = FLj[None, :, None] * X[:, IMGj]; th = b[None, None, :] + jnp.einsum('bgi,ik->bgk', Z, W)
    a = jnp.abs(th); r = (a + jnp.log1p(jnp.exp(-2 * a)) - jnp.log(2.0)).sum(2).mean(1)
    T = jnp.tanh(th); JW = jnp.einsum('bgi,bgk->bik', Z, T) / NI
    return r, jnp.concatenate([T.mean(1), JW.reshape(X.shape[0], -1)], 1)
@jax.jit
def _ronly(X, b, W):
    th = b[None, None, :] + jnp.einsum('bgi,ik->bgk', FLj[None, :, None] * X[:, IMGj], W); a = jnp.abs(th)
    return (a + jnp.log1p(jnp.exp(-2 * a)) - jnp.log(2.0)).sum(2).mean(1)
def ronly(X, b, W): return np.asarray(_ronly(jnp.asarray(X), jnp.asarray(b), jnp.asarray(W)))
def head(X, b, W):
    r, J = _head(jnp.asarray(X), jnp.asarray(b), jnp.asarray(W)); return np.asarray(r), np.asarray(J)
def head_np(X, b, W):
    Z = FL[None, :, None] * X[:, IMG]; th = b[None, None, :] + Z @ W; a = np.abs(th); r = (a + np.log1p(np.exp(-2 * a)) - np.log(2.0)).sum(2).mean(1)
    T = np.tanh(th); return r, np.concatenate([T.mean(1), (np.matmul(Z.transpose(0, 2, 1), T) / NI).reshape(len(X), -1)], 1)
_X = np.where(np.random.default_rng(7).random((64, N)) < 0.5, 1.0, -1.0); _b = np.full(4, 0.3); _W = np.random.default_rng(8).normal(0, 1.0, (N, 4))
_r, _J = head(_X, _b, _W); assert np.abs(ronly(_X, _b, _W) - _r).max() < 1e-12; _r2, _J2 = head_np(_X, _b, _W); _e = 1e-6; _W2 = _W.copy(); _W2[5, 2] += _e
res['head_check'] = dict(jax_vs_np_r=float(np.abs(_r - _r2).max()), jax_vs_np_J=float(np.abs(_J - _J2).max()),
                         fd_dW52=float(np.abs((head_np(_X, _b, _W2)[0] - _r2) / _e - _J2[:, 4 + 5 * 4 + 2]).max()))
log(f"head check {res['head_check']}")
def spins(idx):
    x = reps[idx].astype(np.uint64); return np.where(((x[:, None] >> np.arange(N, dtype=np.uint64)[None, :]) & np.uint64(1)) == 1, 1.0, -1.0)
# --- sample
rng = np.random.default_rng(20261117)
dec = np.clip(np.floor(np.log10(p / p.max())), -12, 0).astype(int)
idx, om, strata = [], [], {}
for d in range(-12, 1):
    I = np.nonzero(dec == d)[0]
    if len(I) == 0: continue
    Wd = float(w_all[I].sum())
    if d >= EXH: idx.append(I); om.append(w_all[I]); strata[str(d)] = dict(weight=Wd, orbits=len(I), mode='exhaustive', rows=len(I)); continue
    k = K4 if d == -4 else FLOOR
    sel = rng.choice(len(I), size=k, replace=True, p=w_all[I] / Wd); uq, cnt = np.unique(I[sel], return_counts=True)
    idx.append(uq); om.append(Wd * cnt / k); strata[str(d)] = dict(weight=Wd, orbits=len(I), mode='sampled', draws=k, rows=len(uq))
S = np.concatenate(idx); om = np.concatenate(om); grp = rng.integers(0, 4, len(S))
np.savez(f'{OUT}/sample{TAG}.npz', idx=S, omega=om, dec=dec[S], group=grp)
kish = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
res['strata'] = strata; res['n_rows'] = len(S); res['omega_sum'] = float(om.sum())
res['ess_L2'] = dict(all=kish(om), **{f'group{g}': kish(om[grp == g]) for g in range(4)}, fit_half=kish(om[grp < 2]), heldout_half=kish(om[grp >= 2])); dump()
log(f"rows {len(S)} omega sum {om.sum():.6f} ESS_L2 {res['ess_L2']} strata {strata}")
# --- kept edges of sampled rows
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r')
o = np.argsort(S); tS = np.empty((len(S), 144), np.int64); tS[o] = np.concatenate([t1[S[o]], t2[S[o]]], 1)
valid = tS >= 0; tt = np.where(valid, tS, 0); kept = valid & (s[S][:, None] * s[tt] < 0); del valid
er, ek = np.nonzero(kept); ey = tt[er, ek]; ex_ = S[er]; del tS, tt, kept
ew = (om[er] / (n[ex_] * p[ex_] ** 2)) * n[ex_] * BS.HW[ek] * p[ex_] * p[ey]; eg = grp[er]
rowQ = np.bincount(er, weights=ew, minlength=len(S))
res['n_edges'] = int(len(er)); res['ess_Q'] = dict(edges=kish(ew), rows_aggregated=kish(rowQ), edges_weighted_by_du2=kish(ew * (u_all[ex_] - u_all[ey]) ** 2),
                                                  fit_half_edges=kish(ew[eg < 2]), heldout_half_edges=kish(ew[eg >= 2]))
res['estimate'] = dict(L2_uu=float((om * u_all[S] ** 2).sum()), Q_uu=float((ew * (u_all[ex_] - u_all[ey]) ** 2).sum()))
res['exact'] = dict(L2_uu=float((w_all * u_all ** 2).sum()), Q_uu=0.004782423569072961)   # Q_uu exact from tangent/tangent.json (same u, p)
dump(); log(f"edges {len(er)} ESS_Q {res['ess_Q']} estimate {res['estimate']} exact {res['exact']}")
xi_all = rng.standard_normal(D)
TG = ('u', 'xi', 'rtheta_other')
def shares(Gs, gs, ys):
    """Gs[g] (P,P), gs[g][t] (P,), ys[g][t]: per-group sufficient statistics."""
    P = Gs[0].shape[0]; Gall = sum(Gs); tr = np.trace(Gall) / P; I = np.eye(P); out = {}
    ev = np.linalg.eigvalsh(Gall); out['rank_1e8'] = int((ev > 1e-8 * ev[-1]).sum()); out['rank_1e12'] = int((ev > 1e-12 * ev[-1]).sum())
    def fit(gr, t, lam):
        Gm = sum(Gs[g] for g in gr); gv = sum(gs[g][t] for g in gr); return np.linalg.solve(Gm + lam * tr * I, gv)
    def sh(gr, t, c):
        Gm = sum(Gs[g] for g in gr); gv = sum(gs[g][t] for g in gr); yy = sum(ys[g][t] for g in gr); return float(1 - (yy - 2 * c @ gv + c @ Gm @ c) / yy)
    for t in TG:
        inner = [sh([1], t, fit([0], t, lam)) for lam in LAMS]; li = int(np.nanargmax(inner)); lam = LAMS[li]
        c = fit([0, 1], t, lam)
        out[t] = dict(heldout=sh([2, 3], t, c), fit_half_insample=sh([0, 1], t, c), lam=lam, inner_scan=inner,
                      insample_all=[sh([0, 1, 2, 3], t, fit([0, 1, 2, 3], t, l_)) for l_ in LAMS])
        # swapped halves (extra, not primary): ridge by group 2 -> 3
        inner2 = [sh([3], t, fit([2], t, l_)) for l_ in LAMS]; c2 = fit([2, 3], t, LAMS[int(np.nanargmax(inner2))]); out[t]['heldout_swapped'] = sh([0, 1], t, c2)
    return out
res['runs'] = []; CH = 8192
for M in MS:
    for sc in SCALES:
        for sd in SEEDS:
            r0 = np.random.default_rng(sd); b = r0.uniform(-sc, sc, M); W = r0.uniform(-sc, sc, (N, M))
            r1 = np.random.default_rng(sd + 1000); b1 = r1.uniform(-sc, sc, M); W1 = r1.uniform(-sc, sc, (N, M))
            P = M + N * M; t = time.time(); JS = np.empty((len(S), P)); r1S = np.empty(len(S))
            for i0 in range(0, len(S), 4096):
                X = spins(S[i0:i0 + 4096]); _, JS[i0:i0 + 4096] = head(X, b, W); r1S[i0:i0 + 4096] = ronly(X, b1, W1)
            TS = dict(u=u_all[S], xi=xi_all[S], rtheta_other=r1S)
            GL, gL, yL = [], [], []
            for g in range(4):
                mk = grp == g; A = JS[mk]; Aw = A * om[mk][:, None]; GL.append(Aw.T @ A)
                gL.append({k_: Aw.T @ TS[k_][mk] for k_ in TG}); yL.append({k_: float((om[mk] * TS[k_][mk] ** 2).sum()) for k_ in TG})
            GQ = [np.zeros((P, P)) for _ in range(4)]; gQ = [{k_: np.zeros(P) for k_ in TG} for _ in range(4)]; yQ = [{k_: 0.0 for k_ in TG} for _ in range(4)]
            for i0 in range(0, len(er), CH):
                e = slice(i0, i0 + CH); X = spins(ey[e]); r1y, Jy = ronly(X, b1, W1), head(X, b, W)[1]
                A = JS[er[e]] - Jy; ww = ew[e]; Aw = A * ww[:, None]; gg = eg[e]
                dys = dict(u=u_all[ex_[e]] - u_all[ey[e]], xi=xi_all[ex_[e]] - xi_all[ey[e]], rtheta_other=r1S[er[e]] - r1y)
                for g in range(4):
                    mk = gg == g
                    if not mk.any(): continue
                    GQ[g] += Aw[mk].T @ A[mk]
                    for k_ in TG: gQ[g][k_] += Aw[mk].T @ dys[k_][mk]; yQ[g][k_] += float((ww[mk] * dys[k_][mk] ** 2).sum())
            rec = dict(M=M, scale=sc, seed=sd, P=P, sec=time.time() - t, L2=shares(GL, gL, yL), Q=shares(GQ, gQ, yQ))
            res['runs'].append(rec); dump()
            log(f"M={M} scale={sc} seed={sd} P={P}: HELD-OUT L2 u {rec['L2']['u']['heldout']:.4f} xi {rec['L2']['xi']['heldout']:.4f} r' {rec['L2']['rtheta_other']['heldout']:.4f}"
                f" | Q u {rec['Q']['u']['heldout']:.4f} xi {rec['Q']['xi']['heldout']:.4f} r' {rec['Q']['rtheta_other']['heldout']:.4f}"
                f" | in-sample u L2 {max(rec['L2']['u']['insample_all']):.4f} Q {max(rec['Q']['u']['insample_all']):.4f} | rank L2 {rec['L2']['rank_1e8']} Q {rec['Q']['rank_1e8']} | {rec['sec']:.0f}s")
            del JS
res['status'] = 'DONE'; dump(); log('DONE')
