"""rangelimit_onehop.py: ARM H OPTION 2 data rung (STORAGE_PROBLEM.md). One-hop-only feature fits of u = r* - m, 6x6 design B round 1, CPU.
usage: python3 rangelimit_onehop.py RL_DIR FEATDIR OUTDIR [NCHUNK_SMOKE]
Re-uses rangelimit_features.py (sha 9ab7455f) conventions exactly: same D-norm (blocked pairs, w = n_x 0.5 HW_k p_x p_y), same 5 contiguous orbit-block folds,
same eps^2 = min D(R-u,R-u)/D(u,u), same lstsq Gram fit. Inputs: FEATDIR/feat.npy columns l, fJA (one hop), fJG (two hops), lnA, VsK (built from G: TWO hops).
New column built here: VsKA = Vs_A/K_A = sum_blocked h A0(y)/A0(x) / sum_kept h A0(y)/A0(x)  (the one-hop version of VsK; same tables as the fJA column).
One-hop set H = (l, fJA, lnA, VsKA). Variant H2 = (l, fJA, lnA, VsKG) is reported separately and labelled two-hop (VsKG uses G ratios)."""
import os, sys, json, time, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
RL, FD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; SMOKE = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
A0 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
RA = json.load(open(f'{RL}/rangelimit_A.json')); m = RA['m']
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n); assert n.sum() == 9075135300
lA = np.load(A0).astype(np.float64); p = np.load(f'{RL}/p.npy'); rs = np.load(f'{RL}/rstar.npy'); lp = np.log(p); assert abs((n * p * p).sum() - 1) < 1e-9
u = rs - m
F5 = np.load(f'{FD}/feat.npy'); assert F5.shape == (D, 5) and np.isfinite(F5).all()
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; JW = BS.JW; RS = 32768
NCH = SMOKE if SMOKE else (D + RS - 1) // RS; DMAX = min(D, NCH * RS)
res = dict(host=os.uname().nodename, smoke=SMOKE, A0=A0, featdir=FD, m=m)
RJ = f'{OUT}/onehop.json'
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ, 'w'), indent=1, default=float)
# new column VsKA from A0 ratios
FT = f'{OUT}/vska.npy'
if os.path.exists(FT) and not SMOKE: vska = np.load(FT); log('vska loaded')
else:
    vska = np.zeros(D)
    for i0 in range(0, DMAX, RS):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        ss = s[i0:i1, None] * s[tt]; blk = va & (ss > 0); kpt = va & (ss < 0)
        ratio = np.exp(np.clip(lA[tt] - lA[i0:i1, None], -700, 700)); VA = (blk * HW * ratio).sum(1); SK = (kpt * HW * ratio).sum(1)
        with np.errstate(divide='ignore', invalid='ignore'): vska[i0:i1] = VA / SK
    if not SMOKE: np.save(FT, vska)
    log('vska built')
res['vska_nonfinite'] = int((~np.isfinite(vska[:DMAX])).sum()); assert res['vska_nonfinite'] == 0
F6 = np.concatenate([F5, vska[:, None]], 1)   # 0 l, 1 fJA, 2 fJG, 3 lnA, 4 VsKG (two-hop), 5 VsKA (one-hop)
wv = n * p * p; mu = (wv[:, None] * F6).sum(0); sd = np.sqrt((wv[:, None] * (F6 - mu) ** 2).sum(0)); Z = (F6 - mu) / sd
res['standardise'] = dict(mu=mu.tolist(), sd=sd.tolist())
H = [0, 1, 3, 5]; H2 = [0, 1, 3, 4]
def monos(S): return [()] + [c for d in (1, 2, 3) for c in itertools.combinations_with_replacement(S, d)]
MONO = list(dict.fromkeys(monos(H) + monos(H2))); NM = len(MONO)
def idx_of(S): return [MONO.index(c) for c in monos(S)]
def poly(Zi):
    out = np.empty((Zi.shape[0], NM))
    for j, c in enumerate(MONO): out[:, j] = np.prod(Zi[:, list(c)], 1) if c else 1.0
    return out
xi = np.random.default_rng(4242).standard_normal(D)
NC = NM + 5; IL, IJA, IJG, IU, IXI = NM, NM + 1, NM + 2, NM + 3, NM + 4
def cols(ix): return np.concatenate([poly(Z[ix]), F6[ix][:, [0, 1, 2]], u[ix, None], xi[ix, None]], 1)
NF = 5; fold_of = np.minimum((np.arange(D) * NF) // D, NF - 1)
Gk = np.zeros((NF, NC, NC)); Wtot = 0.0; npair = 0
for i0 in range(0, DMAX, RS):
    i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
    blk = va & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(blk); x = rr + i0; y = tt[rr, kk]
    w = n[x] * 0.5 * HW[kk] * np.exp(lp[x] + lp[y]); Wtot += w.sum(); npair += w.size
    Cx = cols(np.arange(i0, i1)); dC = Cx[rr] - cols(y); fx = fold_of[i0:i1][rr]
    for f in np.unique(fx):
        mk = fx == f; A = dC[mk]; Gk[f] += A.T @ (w[mk, None] * A)
    if (i0 // RS) % 50 == 0: log(f'gram {i1}/{D}')
np.savez(f'{OUT}/gram_onehop.npz', Gk=Gk, Wtot=Wtot, npair=npair); G = Gk.sum(0)
res['gram'] = dict(Wtot=Wtot, npair=npair, D_uu=G[IU, IU], D_xixi=G[IXI, IXI]); log(f"gram {res['gram']}"); dump()
def fit(Gm, idx, ti):
    Gs = Gm[np.ix_(idx, idx)]; bb = Gm[idx, ti]; sc = np.sqrt(np.diag(Gs)); sc[sc == 0] = 1
    return np.linalg.lstsq(Gs / np.outer(sc, sc), bb / sc, rcond=1e-12)[0] / sc
def eps2(Gm, idx, ti, c): Gs = Gm[np.ix_(idx, idx)]; bb = Gm[idx, ti]; return float((c @ Gs @ c - 2 * c @ bb + Gm[ti, ti]) / Gm[ti, ti])
FITS = {'(a) a l': [IL], '(b) a l + c fJA': [IL, IJA], '(c) cubic one-hop (l,fJA,lnA,VsKA)': idx_of(H),
        '(c2) cubic (l,fJA,lnA,VsKG) [VsKG two-hop]': idx_of(H2), '(c3) cubic (l,fJA) only': idx_of([0, 1]),
        '(d) a l + c fJG [two-hop reference]': [IL, IJG], '(e) random xi': [IXI], 'R = u': None}
res['fits'] = {}
for fn, idx in FITS.items():
    if idx is None: idx = [IU]
    c = fit(G, idx, IU); ein = eps2(G, idx, IU, c); num = den = 0.0
    for k in range(NF):
        ck = fit(G - Gk[k], idx, IU); Gs = Gk[k][np.ix_(idx, idx)]; bb = Gk[k][idx, IU]
        num += ck @ Gs @ ck - 2 * ck @ bb + Gk[k][IU, IU]; den += Gk[k][IU, IU]
    res['fits'][fn] = dict(eps2_in=ein, eps2_cv=float(num / den), n_par=len(idx), coef=c.tolist() if len(c) <= 3 else None)
    log(f"{fn}: eps2 in {ein:.5f} cv {num / den:.5f} n_par {len(idx)} coef {np.round(c, 5).tolist() if len(c) <= 3 else '-'}")
res['fits']['R = 0'] = dict(eps2_in=1.0, eps2_cv=1.0); dump()
# direct pass: D(R-u)/D(u) from e-tables (independent of Gram code)
cf = {k: np.array(res['fits'][k]['coef']) for k in ('(a) a l', '(b) a l + c fJA', '(d) a l + c fJG [two-hop reference]', '(e) random xi')}
Rs = {'(a)': cf['(a) a l'][0] * F6[:, 0], '(b)': cf['(b) a l + c fJA'][0] * F6[:, 0] + cf['(b) a l + c fJA'][1] * F6[:, 1],
      '(d)': cf['(d) a l + c fJG [two-hop reference]'][0] * F6[:, 0] + cf['(d) a l + c fJG [two-hop reference]'][1] * F6[:, 2],
      '(e)': cf['(e) random xi'][0] * xi, 'R=0': 0 * u, 'R=u': u.copy()}
Dee = np.zeros(len(Rs)); Duu = 0.0
for i0 in range(0, DMAX, RS):
    i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
    blk = va & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(blk); x = rr + i0; y = tt[rr, kk]
    w = n[x] * 0.5 * HW[kk] * np.exp(lp[x] + lp[y]); du = u[x] - u[y]; Duu += (w * du * du).sum()
    for j, R in enumerate(Rs.values()): d = (R[x] - u[x]) - (R[y] - u[y]); Dee[j] += (w * d * d).sum()
res['direct'] = {k: float(Dee[j] / Duu) for j, k in enumerate(Rs)}; res['direct_D_uu'] = Duu; log(f"direct eps2 {res['direct']}")
res['status'] = 'DONE'; dump(); log('DONE')
