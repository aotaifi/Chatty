"""lkf_e6.py: 6x6 first-round entry numbers of the kept Lanczos factor from the stored exact psi of the pair product (fnslope_pp base.npz):
E_var of (1 + beta (H - Ea)) psi for beta = -tau (tau 0.04/0.08/0.16, the Lanczos step of the protocol) and the optimum over beta; share of E_var - E0 removed.
Also Hsign=-1 broken-H control. Needs H psi and H H psi (2 matvecs; H psi is checked against the stored hv.npz).  Args: DAT OUTJSON"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S
DAT, OUT = sys.argv[1:3]; T0 = time.time(); meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); N = geo.N; E0 = meta['E0']
psi = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/base.npz')['psi']; hv = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/hv.npz')
nn = sec.n; dot = lambda a, b: float(np.sum(nn * a * b)); psi = psi / np.sqrt(dot(psi, psi))
res = dict(known={}, E0=E0)
def moments(H1, H2):
    # K = H - Ea; with psi, H psi = H1, H H psi = H2.  m_j = <psi|K^j|psi> via H powers
    d = lambda a, b: dot(a, b)
    Ea = d(psi, H1); K1 = H1 - Ea * psi; K2 = H2 - Ea * H1 - Ea * K1   # K K psi = H K1 - Ea K1 ; H K1 = H2 - Ea H1
    K2 = H2 - Ea * H1 - Ea * K1
    return Ea, K1, K2
def study(H1, H2, tag):
    Ea, K1, K2 = moments(H1, H2); a11 = dot(K1, K1); a12 = dot(K1, K2); a22 = dot(K2, K2)
    # chi = psi + b K1;  <chi|H|chi> = Ea<chi|chi> + <chi|K|chi>; <chi|K|chi> = 2 b <psi|K K1>... use <psi|K|psi>=0, <psi|K1>=a11? careful: <psi|K psi> = 0, <K1|psi>=0
    # <chi|chi> = 1 + b^2 a11 ; <chi|K|chi> = 2 b a11 + b^2 a12   (psi K K1 = <K1|K1>=a11, K1 K K1 = a12)
    E = lambda b: Ea + (2 * b * a11 + b * b * a12) / (1 + b * b * a11)
    out = dict(Ea=Ea, dE_site_plain=(Ea - E0) / N, var=a11, a12=a12)
    for tau in (0.04, 0.08, 0.16):
        b = -tau; out[f'tau{tau}'] = dict(dE_site=(E(b) - E0) / N, removed=(Ea - E(b)) / (Ea - E0))
    bs = np.linspace(-1.0, 0, 20001); es = np.array([E(b) for b in bs]); i = int(np.argmin(es))
    out['optimal'] = dict(beta=float(bs[i]), dE_site=(es[i] - E0) / N, removed=(Ea - es[i]) / (Ea - E0))
    res[tag] = out; json.dump(res, open(OUT, 'w'), indent=1, default=float); print(tag, json.dumps(out), flush=True)
H1 = sec.Hv(psi); res['known']['Hpsi_vs_stored_maxrel'] = float(np.abs(H1 - hv['gm0']).max() / np.abs(hv['gm0']).max()); print('H psi check', res['known'], time.time() - T0, flush=True)
H2 = sec.Hv(H1); study(H1, H2, 'correct_H')
# broken H: d0 v - offdiag v
Hb = lambda v: 2 * sec.d0 * v - sec.Hv(v); B1 = Hb(psi); B2 = Hb(B1); study(B1, B2, 'broken_H_wrong_exchange_sign')
res['core_s'] = time.time() - T0; json.dump(res, open(OUT, 'w'), indent=1, default=float)
