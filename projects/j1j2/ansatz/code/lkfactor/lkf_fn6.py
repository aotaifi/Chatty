"""lkf_fn6.py RUN: exact 6x6 fixed-node energies of the pair product rpT1_pp and of its kept Lanczos factor chi = [1 + beta (H - E)] psi.
(i)  lattice FN energy with the guide's OWN amplitudes: symk6lib Sector.fn_solve(g), a = |g| (floor 1e-15), s = sign g (g >= 0 -> +), in the exact T x flip sector
     (126M reps; same call as fngrad/fs_base.py, whose record E_FN = 4.7738282682649765e-5/site above E0 is the known case).  V_sf(x) = sum_sf H_xx' a(x')/a(x).
(ii) signs-only floor: fn_floor.py (committed code, unchanged) on the 15.8M C4v-orbit basis of stall6/csr.  fn_floor starts from the ViT ratios lP0 (NOT the guide's amplitudes), so its
     hist[0] is neither (i) nor the floor; the floor is the limit of the self-consistent amplitude iteration at fixed signs.  Signs mapped by orbit reps = {i : min_p pidx[p,i] == i}
     (checked: orbit sizes reproduce stall6 norb exactly), sign(chi) of the 126M table restricted to reps.
Guides: pp, one-strength opt (beta -0.1936), two-strength (-0.191 H1, -0.195 H2), tau 0.08 (beta -0.08), broken: beta = +0.1936 (variational and FN must get worse).
Floors are started as subprocesses of the four signs pp / opt / two / tau08 while the (i) solves run."""
import sys, os, json, time, subprocess, numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S
RUN = sys.argv[1]; NSOL = int(os.environ.get('FLOOR_SOLVES', '12')); T0 = time.time()
DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; OUTD = '/scratch/a/A.Otaifi/fn6_data'; os.makedirs(OUTD, exist_ok=True)
FF = os.path.join(HERE, '..', 'fn_floor.py'); RESF = f'{RUN}/fn6_results.json'
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:6.0f}s', *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N; E0 = meta['E0']
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), E0); nn = sec.n
dot = lambda a, b: float(np.sum(nn * a * b))
res = dict(E0=E0, N=N, known={}, guides={}, floors={})
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RESF + '.tmp', 'w'), indent=1, default=float); os.replace(RESF + '.tmp', RESF)
@njit(parallel=True)
def diag_split(R, BI, BJ, JB, nb1, out1, out2):
    for u in prange(R.shape[0]):
        c = R[u]; a1 = 0.0; a2 = 0.0
        for b in range(BI.shape[0]):
            same = ((c >> np.uint64(BI[b])) & np.uint64(1)) == ((c >> np.uint64(BJ[b])) & np.uint64(1))
            v = 0.25 * JB[b] * (1.0 if same else -1.0)
            if b < nb1: a1 += v
            else: a2 += v
        out1[u] = a1; out2[u] = a2
d01 = np.empty(sec.D); d02 = np.empty(sec.D); diag_split(np.asarray(R), geo.BI, geo.BJ, geo.JB, geo.NB // 2, d01, d02)
res['known']['diag_split_maxabs'] = float(np.abs(d01 + d02 - sec.d0).max())
def Hpart(which, v):
    s1, s2 = sec.J1h, sec.J2h
    sec.J1h = s1 if which == 1 else 0.0; sec.J2h = s2 if which == 2 else 0.0
    off = sec.Hv(v) - sec.d0 * v; sec.J1h, sec.J2h = s1, s2
    return (d01 if which == 1 else d02) * v + off
psi = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/base.npz')['psi']; psi = psi / np.sqrt(dot(psi, psi))
hv = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/hv.npz')['gm0']
H1p = Hpart(1, psi); H2p = Hpart(2, psi)
res['known']['H1psi+H2psi_vs_stored_hv'] = float(np.abs(H1p + H2p - hv).max() / np.abs(hv).max())
E1 = dot(psi, H1p); E2 = dot(psi, H2p); Ea = E1 + E2; res.update(E1=E1, E2=E2, Ea=Ea)
Kp = hv - Ea * psi; K1 = H1p - E1 * psi; K2 = H2p - E2 * psi
BOPT = -0.1936; B1, B2 = -0.191, -0.195
G = {'pp': psi, 'opt': psi + BOPT * Kp, 'two': psi + B1 * K1 + B2 * K2, 'tau08': psi - 0.08 * Kp, 'broken_plusbeta': psi - BOPT * Kp}
BETA = {'pp': None, 'opt': BOPT, 'two': [B1, B2], 'tau08': -0.08, 'broken_plusbeta': -BOPT}
del H1p, H2p, K1, K2
log('guides built', res['known'])
# ---- signs on the C4v-orbit-rep basis (stall6 csr basis) and floors
p = np.load(f'{DAT}/pidx.npy', mmap_mode='r'); m = np.min(p, axis=0); reps = np.flatnonzero(m == np.arange(len(m))); del p
assert len(reps) == 15804956
nb = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/stall6/csr/norb.npy').astype(np.int64)
lab = np.searchsorted(reps, m); assert np.array_equal(np.bincount(lab, weights=n.astype(np.int64), minlength=len(reps)).astype(np.int64), nb); del lab
res['known']['orbit_sizes_match_stall6_norb'] = True
procs = {}
for k in ('pp', 'opt', 'two', 'tau08'):
    g = G[k]; sg = np.where(g >= 0, 1.0, -1.0)
    res['known'][f'orbit_sign_consistent_{k}'] = bool(np.array_equal(sg, sg[m]))
    flip = float(np.sum(nn * psi ** 2 * (sg != np.where(psi >= 0, 1.0, -1.0))))
    res['guides'].setdefault(k, {})['sign_flip_born_weight_vs_pp'] = flip; res['guides'][k]['n_neg_rep'] = int((sg[reps] < 0).sum())
    d = f'{OUTD}/floor_{k}'; os.makedirs(d, exist_ok=True); np.save(f'{d}/sign.npy', sg[reps])
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    procs[k] = subprocess.Popen([sys.executable, FF, d, f'{d}/sign.npy', '--solves', str(NSOL)], stdout=open(f'{d}/floor.log', 'a'), stderr=open(f'{d}/floor.err', 'a'), env=env)
    log(f'floor {k} started pid {procs[k].pid}')
open(f'{RUN}/floor_pids.txt', 'w').write('\n'.join(f'{k} {pr.pid}' for k, pr in procs.items()) + '\n'); dump()
# ---- (i) own-amplitude FN
for k, g in G.items():
    t = time.time(); Hg = sec.Hv(g); Ev = dot(g, Hg) / dot(g, g); del Hg
    E, info = sec.fn_solve(g, tol=1e-7, verbose=None)
    res['guides'].setdefault(k, {}).update(beta=BETA[k], E_var=Ev, dE_var_site=(Ev - E0) / N, E_FN_own=E, dE_FN_own_site=(E - E0) / N, info=info,
                                            ok_order=bool(E0 - 1e-9 <= E <= Ev + 1e-9)); dump()
    log(f'(i) {k}: var {(Ev - E0) / N:.6e} FN {(E - E0) / N:.6e} it {info["it"]} res {info["res"]:.1e} {time.time() - t:.0f}s')
pp = res['guides']['pp']
for k, r in res['guides'].items():
    r['fn_own_removed_share'] = (pp['E_FN_own'] - r['E_FN_own']) / (pp['E_FN_own'] - E0); r['var_removed_share'] = (pp['E_var'] - r['E_var']) / (pp['E_var'] - E0)
dump()
# ---- (ii) floors
for k, pr in procs.items():
    rc = pr.wait(); fj = f'{OUTD}/floor_{k}/floor.json'
    if rc != 0 or not os.path.exists(fj): res['floors'][k] = dict(rc=rc); log(f'floor {k} FAILED rc {rc}'); continue
    f = json.load(open(fj)); h = f['hist']; a_, b_, c_ = h[-3:]
    res['floors'][k] = dict(rc=rc, hist_site=h, last=h[-1], aitken=c_ - (c_ - b_) ** 2 / (c_ - 2 * b_ + a_), last_ratio=(c_ - b_) / (b_ - a_), max_res=max(i['res'] for i in f['info']), nsolve=len(h))
    log(f'(ii) floor {k}: last {h[-1]:.6e} aitken {res["floors"][k]["aitken"]:.6e} ratio {res["floors"][k]["last_ratio"]:.3f}')
if all('last' in res['floors'].get(k, {}) for k in ('pp', 'opt', 'two', 'tau08')):
    for key in ('last', 'aitken'):
        base = res['floors']['pp'][key]
        for k in ('opt', 'two', 'tau08'): res['floors'][k][f'removed_share_{key}'] = (base - res['floors'][k][key]) / base
dump(); log('DONE')
