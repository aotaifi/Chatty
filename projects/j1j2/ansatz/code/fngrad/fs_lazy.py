"""fs_lazy.py DAT OUT RUNDIR: one-lazy-sweep slope vectors (fngrad item 4b / fg_lazy.py).  rho_0 = 1, rho <- (1 + T) rho / 2 with T = (D - E_FN)^-1 B (kept-bond sum, amplitude-ratio frame),
model gradient g_model(rho) = sum_sf (J/2) psi_y (rho_y^2 - rho_x^2) (same formula as the true gradient with rho = phi/a).  m in FS_LAZY_M (default 1,2,5,10).  Writes OUT/lazy.npz (gm<m> vectors, ms)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, fgtab as T, symk6lib as S, amplib as AL
DAT, OUT, RUNDIR = sys.argv[1:4]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS lazy', *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); amp = AL.Amp(sec, log=log)
b = json.load(open(f'{RUNDIR}/base.json')); z = np.load(f'{OUT}/base.npz'); psi = z['psi']; phi = z['phi']; EFN = b['E_FN_site'] * N + sec.E0
s_ = amp.signs(psi); a_ = np.maximum(np.abs(psi), 1e-15); Dg = np.empty(sec.D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s_, a_, sec.d0, Dg)
assert (Dg - EFN).min() > 0; invden = 1.0 / (Dg - EFN); del Dg
ML = [int(x) for x in os.environ.get('FS_LAZY_M', '1,2,5,10').split(',')]; rho = np.ones(sec.D); tmp = np.empty(sec.D); lz = {}; chk = {}
rho_star = phi / a_; p = sec.n * psi ** 2
for m in range(1, max(ML) + 1):
    T._tapply(amp.indptr, amp.idx, sec.J1h, sec.J2h, s_, a_, rho, invden, tmp); rho = 0.5 * (rho + tmp)
    if m in ML:
        lz[f'gm{m}'] = T.g_model(amp, psi, rho); G = lz[f'gm{m}'] / psi if False else None
        chk[m] = dict(g_dot_psi=float(np.sum(sec.n * psi * lz[f'gm{m}'])), G2_born=float(np.sum(sec.n * lz[f'gm{m}'] ** 2)), cos_rho_with_exact=float(np.sum(p * rho * rho_star) / np.sqrt(np.sum(p * rho ** 2) * np.sum(p * rho_star ** 2))))
        log('m', m, chk[m])
gx = T.g_model(amp, psi, rho_star); gt = z['gtrue']; chk['exact_rho_vs_gtrue_maxrel'] = float(np.abs(gx - gt).max() / np.abs(gt).max())
np.savez(f'{OUT}/lazy.npz', ms=np.array(ML), **lz); json.dump(dict(ms=ML, check=chk, core_h=(time.time() - T0) / 3600 * NT), open(f'{RUNDIR}/lazy.json', 'w'), indent=1, default=float); log('DONE', chk)
