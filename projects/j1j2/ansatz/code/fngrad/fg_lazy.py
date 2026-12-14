"""fg_lazy.py STATE DAT OUT RUNDIR: item (4b): rho_m from m lazy sweeps rho <- (1 + T) rho / 2, T = (D - E_FN)^-1 B, rho_0 = 1, m = 1..MMAX.
Function-space cosine (|psi|^2 metric) of G_m = g_model(rho_m)/psi with the true G = g/psi (phi from fg_tables); smallest m with cos >= 0.9; one-sweep cosine; known case at the largest m
(also cos of rho_m with phi/a).  Writes RUNDIR/lazy_STATE.json and the G_m at the importance sample (OUT/fm_STATE.npz) for the parameter-space cosines (fg_acc2.py)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fgtab as T, symk6lib as S, amplib as AL
STATE, DAT, OUT, RUNDIR = sys.argv[1:5]; MMAX = int(os.environ.get('MMAX', '40')); NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS lazy', STATE, *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); E0 = sec.E0; N = geo.N
amp = AL.Amp(sec, tol=1e-6, log=log)
psi = np.load(f'{OUT}/psi_{STATE}.npy'); phi = np.load(f'{OUT}/phi_{STATE}.npy'); tb = json.load(open(f'{RUNDIR}/tables_{STATE}.json')); EFN = tb['E_FN_site'] * N + E0
s = amp.signs(psi); a = np.maximum(np.abs(psi) / np.sqrt(np.sum(sec.n * psi * psi)), 1e-15)
Dg = np.empty(sec.D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, sec.d0, Dg); invden = 1.0 / (Dg - EFN); assert (Dg - EFN).min() > 0; del Dg
p = sec.n * psi * psi; p /= p.sum()
G = T.g_model(amp, psi, phi / a) / psi; G2 = float(np.sum(p * G * G)); rho_star = phi / a
cosb = lambda X, Y: float(np.sum(p * X * Y) / np.sqrt(np.sum(p * X * X) * np.sum(p * Y * Y)))
res = dict(state=STATE, E_FN_total=EFN, G2=G2, m=[], cos_born=[], norm_ratio=[], cos_rho_with_exact_rho=[], cos_unweighted=[])
rho = np.ones(sec.D); tmp = np.empty(sec.D); keep = {}; KEEP = (1, 2, 3, 5, 10, 20, 40)
for m in range(1, MMAX + 1):
    T._tapply(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, rho, invden, tmp); rho = 0.5 * (rho + tmp)
    Gm = T.g_model(amp, psi, rho) / psi
    c = cosb(Gm, G); res['m'].append(m); res['cos_born'].append(c); res['norm_ratio'].append(float(np.sqrt(np.sum(p * Gm * Gm) / G2)))
    res['cos_rho_with_exact_rho'].append(cosb(rho, rho_star)); res['cos_unweighted'].append(float(Gm @ G / np.sqrt((Gm @ Gm) * (G @ G))))
    if m in KEEP: keep[m] = Gm.copy()
    else: keep.setdefault('pending', {})[m] = None
    if m % 5 == 0 or m <= 3: log('m', m, 'cos_born', round(c, 5), 'norm ratio', round(res['norm_ratio'][-1], 4), 'cos(rho, rho*)', round(res['cos_rho_with_exact_rho'][-1], 5))
    if c >= 0.9 and 'm_first_ge_0.9' not in res:
        res['m_first_ge_0.9'] = m; keep[m] = Gm.copy()
keep.pop('pending', None)
res['one_sweep_cos_born'] = res['cos_born'][0]; res['largest_m'] = MMAX; res['cos_born_at_largest_m'] = res['cos_born'][-1]; res['kept_m_for_param_space'] = sorted(keep)
sm = np.load(f'{OUT}/samples_{STATE}.npz'); ids = sm['ids']
np.savez(f'{OUT}/fm_{STATE}.npz', F=np.stack([keep[m][ids] for m in sorted(keep)], 1), Fbar=np.array([float(np.sum(p * keep[m])) for m in sorted(keep)]), m=np.array(sorted(keep)))
res['core_h'] = (time.time() - T0) / 3600 * NT; json.dump(res, open(f'{RUNDIR}/lazy_{STATE}.json', 'w'), indent=1, default=float); log('DONE', res['one_sweep_cos_born'], res.get('m_first_ge_0.9'), res['cos_born_at_largest_m'])
