"""lkf_test4.py DAT OUT: 4x4 controls and the full item-4 table in the exact T x flip sector (projected pair product)."""
import sys, json, numpy as np, time
sys.path.insert(0, '.'); import lkf_lib as K, run6
DAT, OUT, WHICH = sys.argv[1:4]; BASE=DAT+'/base4.npz'; geo, sec, pidx, gs = run6.load(4, DAT); N = 16
res = {}
fam = K.Fam(geo, sec, pidx, gs=gs, log=print)
import os
if not os.path.exists(BASE):
    best=None
    for seed in range(2):
        f0 = 0.3 * np.random.default_rng(seed).standard_normal((N, N)); f, r = fam.optimise_base(f0, 700)
        E, g = fam.energy_grad(f); print('seed', seed, (E - sec.E0) / N, np.linalg.norm(g), flush=True)
        if best is None or E < best[0]: best = (E, f, seed)
    np.savez(BASE, E=best[0], f=best[1], seed=best[2]); sys.exit()
z=np.load(BASE); E0p, f0, seed = float(z['E']), z['f'], int(z['seed']); res['base'] = dict(seed=seed, dE_site=(E0p - sec.E0) / N, E0_total=sec.E0)
# controls: gradient vs finite differences (kept factor loss), H symmetry
rng = np.random.default_rng(5); y0 = fam.normalise(fam.psi_raw(f0)); Ea = fam.energy(y0); t, _ = fam.step_target(y0, 0.08)
ft = f0 + 0.02 * rng.standard_normal((N, N)); u = rng.standard_normal((N, N)); u /= np.linalg.norm(u)
l, g, b, _ = fam.loss_grad(ft, t, Ea); e = 1e-6
fd = (fam.loss_grad(ft + e * u, t, Ea, want_grad=False)[0] - fam.loss_grad(ft - e * u, t, Ea, want_grad=False)[0]) / (2 * e)
res['ctl_grad_fd_rel'] = abs(fd - np.sum(g * u)) / abs(fd)
v, w = rng.standard_normal(sec.D), rng.standard_normal(sec.D); res['ctl_H_sym'] = abs(fam.dot(v, fam.H(w)) - fam.dot(w, fam.H(v)))
res['ctl_Evar_ge_E0'] = bool(E0p >= sec.E0)
# first order share (tangent) of the plain step vs finite refit at small tau
Sm, Dh, ph = fam.tangent_metric(f0); hv = fam.H(ph); E = fam.dot(ph, hv); rr = hv - E * ph; c = Dh.T @ (fam.n * rr)
ev, V = np.linalg.eigh(Sm); mu = ev[-1]; k = ev > 1e-10 * mu; tang = float(np.sum((V.T @ c)[k] ** 2 / ev[k]) / fam.dot(rr, rr)); res['tangent_share_plain_pinv'] = tang
R = fam.precond(Sm)
tauL = []
for tau in (1e-4, 1e-3):
    o, _, _ = fam.loop(f0, tau, 1, kept=False, R=R, maxiter=300); tauL.append((tau, o[1]['share']))
res['plain_small_tau_share'] = tauL
res['plain_vs_tangent_check'] = 'plain refit share at small tau must approach tangent_share_plain_pinv'
def go(name, fm, kept, tau, rounds=4, R_=R, maxiter=150, maxfun=None):
    t0 = time.time(); o, f, Ea = fm.loop(f0, tau, rounds, kept=kept, R=R_, maxiter=maxiter, maxfun=maxfun); res[name] = o
    print(name, [round(x.get('share', 1), 4) for x in o], 'dE_site', [x['dE_site'] for x in o], round(time.time() - t0, 1), 's', flush=True)
if WHICH == 'ctl':
    Kp = fam.H(y0) - Ea * y0; best = None
    for a in np.linspace(-0.6, 0, 601):
        e_ = fam.energy(y0 + a * Kp)
        if best is None or e_ < best[0]: best = (e_, a)
    res['krylov_opt'] = dict(alpha=best[1], removal=(Ea - best[0]) / (Ea - sec.E0))
elif WHICH.startswith('kept') or WHICH.startswith('plain'):
    kind, tau = WHICH.split('_')[:2]; tau = float(tau); kept = kind == 'kept'
    go(WHICH, fam, kept, tau)
elif WHICH == 'noprecond': go(WHICH, fam, True, 0.08, R_=None)
elif WHICH.startswith('maxfun'): go(WHICH, fam, True, 0.08, maxfun=int(WHICH[6:]))
elif WHICH == 'broken': go(WHICH, K.Fam(geo, sec, pidx, Hsign=-1.0, scale=fam.ctx.scale), True, 0.08)
json.dump(res, open(OUT + '_' + WHICH + '.json', 'w'), indent=1, default=float)
