"""k4_known_cases.py OUT.json: known cases of the K4 kernel (see k4lib docstring).  Sign derivation: psi(w2)/psi(w1) for one exchange = (par ratio (-1)^(j-i)) x (sorting sign (-1)^(j-i-1)) x slot-determinant ratio = -ratio_slot.
1 unprojected 8x8 pair product (pp8_pure stageA params): table H psi vs explicit sum over the 256 bonds, each psi(x^b) a full determinant; 200 random Sz=0 configs; broken corner must fail.
2 projected psi_3 (1024 images): same, 25 configs (psi_3 walkers); explicit per-bond sum over images of full determinants.
3 neighbour values: t(y_a) from x's tables vs a fresh kernel evaluation at y_a (as its own x), 60 moves, plus 4 against full determinants; broken must fail."""
import sys, json, numpy as np, time
import k4lib as K, k4_ref as R
R0 = '/project/theorie/a/A.Otaifi/runs/j1j2/'
out = {}
rng = np.random.default_rng(7)
def load_f(p):
    f = np.array(np.load(p)['f'], float); return 0.5 * (f + f.T) * (1 - np.eye(len(f)))
def relerr(a, b, scale): return float(np.max(np.abs(a - b) / scale))
# ---- case 1
f1 = load_f(R0 + 'pp8_pure/stageA/inputs/pp_params_final.npz'); lat1 = K.PL.lattice(8, 'none')
X = np.array([rng.permutation(np.r_[np.ones(32), -np.ones(32)]) for _ in range(200)])
for brk in (None, 'corner'):
    g = K.K4Guide(f1, 8, 'none', alpha=-0.184232170203215, E=-31.92169, mode='t', wchunk=50, gc=1, broken=brk); v = g.values(X); worst = 0; wt = 0; scs = []
    for i in range(len(X)):
        px, Hx, (ys, py, ks) = R.H_explicit(f1, X[i], lat1); sc = np.exp(-v['m'][i]); scale = abs(px) * 0 + np.abs(0.25 * np.sum(lat1.JB * X[i][lat1.BI] * X[i][lat1.BJ]) * px) + np.dot(ks, np.abs(py))
        worst = max(worst, abs(v['H'][i] / sc - Hx) / scale); wt = max(wt, abs(v['psi'][i] / sc - px) / abs(px))
    out[f'case1_{brk}'] = dict(n=len(X), max_rel_H=worst, max_rel_psi=wt); print('case1', brk, out[f'case1_{brk}'], flush=True)
# ---- case 2
p3 = R0 + 'wsloop_8x8/k4/inputs/psi3_params.npz'; f3 = load_f(p3); lat3 = K.PL.lattice(8, 'full')
X3 = np.load(R0 + 'wsloop_8x8/k4/inputs/X0_psi3end.npy')[:25].astype(float)
for brk in (None, 'corner'):
    g = K.K4Guide(f3, 8, 'full', alpha=-0.184232170203215, E=-31.92169, mode='t', wchunk=25, gc=8, broken=brk); v = g.values(X3); worst = 0; wt = 0
    for i in range(len(X3)):
        px, Hx, (ys, py, ks) = R.H_explicit(f3, X3[i], lat3); sc = np.exp(-v['m'][i]); scale = np.abs(0.25 * np.sum(lat3.JB * X3[i][lat3.BI] * X3[i][lat3.BJ]) * px) + np.dot(ks, np.abs(py))
        worst = max(worst, abs(v['H'][i] / sc - Hx) / scale); wt = max(wt, abs(v['psi'][i] / sc - px) / abs(px))
    out[f'case2_{brk}'] = dict(n=len(X3), max_rel_H=worst, max_rel_psi=wt); print('case2', brk, out[f'case2_{brk}'], flush=True)
# ---- case 3
al, E = -0.184232170203215, -31.92169
for brk in (None, 'corner'):
    g = K.K4Guide(f3, 8, 'full', alpha=al, E=E, mode='t', wchunk=30, gc=8, broken=brk)
    Xs = np.load(R0 + 'wsloop_8x8/k4/inputs/X0_psi3end.npy')[30:60].astype(float); v = g.values(Xs)
    Ys = []; ref = []; mv = []
    for i in range(len(Xs)):
        bs = rng.choice(np.nonzero(v['anti'][i])[0], 2, replace=False)
        for b in bs:
            y = Xs[i].copy(); y[lat3.BI[b]], y[lat3.BJ[b]] = y[lat3.BJ[b]], y[lat3.BI[b]]; Ys.append(y); mv.append((i, b))
    Ys = np.array(Ys); vy = g.values(Ys); worst = 0
    for k, (i, b) in enumerate(mv):
        # ratio t(y)/t(x) from x tables vs fresh at y (scales differ: compare ratios)
        r_upd = v['t_y'][i, b] / v['t'][i]; r_fresh = (vy['t'][k] * np.exp(vy['m'][k])) / (v['t'][i] * np.exp(v['m'][i]))
        pr_upd = v['psi_y'][i, b] / v['psi'][i]; pr_fresh = (vy['psi'][k] * np.exp(vy['m'][k])) / (v['psi'][i] * np.exp(v['m'][i]))
        worst = max(worst, abs(r_upd / r_fresh - 1), abs(pr_upd / pr_fresh - 1))
    exp_err = 0
    for k in rng.choice(len(mv), 4, replace=False):
        i, b = mv[k]; py, Hy, _ = R.H_explicit(f3, Ys[k], lat3); px, Hx, _ = R.H_explicit(f3, Xs[i], lat3)
        tx = px * (1 - al * E) + al * Hx; ty = py * (1 - al * E) + al * Hy
        exp_err = max(exp_err, abs((v['t_y'][i, b] / v['t'][i]) / (ty / tx) - 1))
    out[f'case3_{brk}'] = dict(n_moves=len(mv), max_rel_vs_fresh=float(worst), n_explicit=4, max_rel_vs_explicit=float(exp_err)); print('case3', brk, out[f'case3_{brk}'], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
