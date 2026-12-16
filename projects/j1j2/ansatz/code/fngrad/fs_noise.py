"""fs_noise.py DAT OUT RUNDIR RIDGE: noise of the mixed estimate along d (item 76).  Tables of psi at theta +- eps dhat (dhat: S-norm 1 direction of the ridge solution) give the exact
directional derivative Dpsi_d (no division by psi); A_d(x) = sum_{y sv} h (Dpsi_y/psi_x - psi_y Dpsi_x/psi_x^2).  Reports <A_d> under phi^2, under psi^2 (must vanish), mixed weight |psi| phi,
SNR = |<A_d>_m| / sigma_m(A_d), 2<A_d>_m/<A_d>_{phi^2}, and the cross-check g.dhat from (i) the moment pass, (ii) sum n g_true Dpsi_d."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S
DAT, OUT, RUNDIR, RIDGE = sys.argv[1:5]; EPS = float(os.environ.get('FS_EPS', '1e-4')); NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time(); SIGN = float(os.environ.get('FS_SIGN', '1'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS noise', RIDGE, *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0'])
b = json.load(open(f'{RUNDIR}/base.json')); z = np.load(f'{OUT}/base.npz'); f0 = np.load(f'{OUT}/f_base.npy'); sg = np.load(f'{OUT}/S_g.npz'); psi = z['psi']; phi = z['phi']; gt = z['gtrue']
d = SIGN * np.load(f'{OUT}/dirs.npz')['d_' + RIDGE]; dh = d / np.sqrt(d @ sg['S'] @ d)
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=log, scale=b['scale'])
pp = ctx.psi_raw(f0 + EPS * dh.reshape(N, N)); pm = ctx.psi_raw(f0 - EPS * dh.reshape(N, N)); Dp = (pp - pm) / (2 * EPS) / b['sqrt_nrm']; del pp, pm
nn = sec.n; res = dict(ridge=RIDGE, eps=EPS, g_dot_dhat_moments=float(sg['g'] @ dh), g_dot_dhat_tables=float(np.sum(nn * gt * Dp)), slope_check_note='dE_FN/dt along dhat')
A = F.A_vec(ctx.amp, psi, Dp); a = np.abs(psi)
w2 = nn * phi ** 2; m = nn * a * phi; m = m / m.sum()
Aphi2 = float(np.sum(w2 * A)); Apsi2 = float(np.sum(nn * psi ** 2 * A)); Am = float(np.sum(m * A)); A2m = float(np.sum(m * A * A)); sig = float(np.sqrt(A2m - Am ** 2))
c = m * A * A; cs = np.sort(c)[::-1]
res.update(A_phi2=Aphi2, A_psi2_should_vanish=Apsi2, A_mixed=Am, sigma_mixed=sig, SNR=abs(Am) / sig, two_Am_over_Aphi2=2 * Am / Aphi2, A2_mixed=A2m, share_top_1em6_of_A2=float(cs[:max(1, int(1e-6 * len(cs)))].sum() / cs.sum()),
           share_top_1em4_of_A2=float(cs[:max(1, int(1e-4 * len(cs)))].sum() / cs.sum()), ess_mixed=float(1 / np.sum(m ** 2)), max_m=float(m.max()), core_h=(time.time() - T0) / 3600 * NT)
# truncation: drop the K configurations that carry the largest share of <A^2>_m (heavy tail), recompute mean / sigma with the remaining mixed weights
KK = min(int(os.environ.get('FS_KK', '200000')), len(c) - 1); order = np.argpartition(-c, KK - 1)[:KK]; order = order[np.argsort(-c[order])]; res['truncation'] = {}
for K in [k for k in (0, 1, 10, 100, 1000, 10000, 100000, 200000, 300000, 1000000, 3000000, 10000000) if k <= KK]:
    w = m.copy(); w[order[:K]] = 0.0; sw = w.sum(); mu_ = float(np.sum(w * A) / sw); v_ = float(np.sum(w * A * A) / sw - mu_ ** 2)
    res['truncation'][str(K)] = dict(A_mean=mu_, sigma=float(np.sqrt(v_)), SNR=abs(mu_) / float(np.sqrt(v_)), dropped_mixed_weight=float(m[order[:K]].sum()), dropped_born_weight=float(np.sum((nn * psi ** 2)[order[:K]])), max_abs_psi_dropped=float(a[order[:K]].max()) if K else 0.0)
res['top10'] = [dict(i=int(i), A=float(A[i]), psi=float(psi[i]), phi=float(phi[i]), m=float(m[i]), share_A2=float(c[i] / c.sum())) for i in order[:10]]
json.dump(res, open(f'{RUNDIR}/noise_{RIDGE}{os.environ.get("FS_SUF", "")}.json', 'w'), indent=1, default=float); log('DONE', res)
