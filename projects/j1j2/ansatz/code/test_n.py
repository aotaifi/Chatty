"""test_n.py: pre-registered Test N (PLAN_pfaffian.md "Test N"), CPU numpy, sign s1 (pfaffian_z/s1.npy) throughout.
usage: python3 test_n.py OUTDIR SIGMA SEED [bench]
Bank h_j(x) = sum over 576 images g of ln cosh(b_j + sum_i W_j(i) z_g(i)), W ~ N(0,sigma^2/36), b ~ N(0,sigma^2) (default_rng(SEED) normals
scaled by sigma, so sigma=1 and 2 share the draw), M=128 first columns nested. Features for all orbit reps (float64 compute, stored float32,
column-centred by the first-chunk mean: the constant is free in the D-metric, which uses pair differences). D-metric normal equations over
all blocked pairs at s1, weighted by each target's own phi. Stages cached in OUTDIR."""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # must precede the numpy import (9.7 h lost to 9x10 BLAS threads)
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS

OUT = sys.argv[1]; SIGMA = float(sys.argv[2]); SEED = int(sys.argv[3]); BENCH = len(sys.argv) > 4 and sys.argv[4] == 'bench'
NW = int(os.environ.get('TESTN_WORKERS', '9'))
os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
Z = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z'; SC = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_screen'
CR = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
PHI2PP = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r1/target_la_s1.npy'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/ll6/data/psi0_6x6_table.npz'
HW = BS.HW; RS = 65536; L = 6; NSITE = 36; M = 128
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
reps = np.load(REPS)['reps']; assert reps.shape == (D,)

# ---------------- group (rbmpp_lib.Lattice.space_group, proj 'full': 288 elements x flip)
site = lambda x, y: (x % L) + L * (y % L)
def pm(f):
    p = np.empty(NSITE, np.int64)
    for y in range(L):
        for x in range(L):
            xx, yy = f(x, y); p[site(x, y)] = site(xx, yy)
    return p
c4 = pm(lambda x, y: (-y, x)); sx = pm(lambda x, y: (-x, y)); r_ = np.arange(NSITE); pts = []
for k in range(4):
    for refl in (False, True):
        q = r_.copy()
        for _ in range(k): q = c4[q]
        if refl: q = sx[q]
        pts.append(q)
GRP = []
for ty in range(L):
    for tx in range(L):
        t = pm(lambda x, y: (x + tx, y + ty))
        for q in pts: GRP.append(t[q])
GRP = np.array(GRP); assert GRP.shape == (288, 36)
INV = np.argsort(GRP, axis=1)
rng = np.random.default_rng(SEED); Wn = rng.standard_normal((NSITE, M)); bn = rng.standard_normal(M)
Wt = Wn * SIGMA / 6.0; bt = bn * SIGMA
WALL = np.ascontiguousarray(Wt[INV].transpose(1, 0, 2).reshape(NSITE, 288 * M))   # [k, g*M+j] = W[INV[g,k], j]
SH = np.arange(36, dtype=np.uint64)
def bits(r): return ((r[:, None] >> SH[None, :]) & np.uint64(1)).astype(np.float64) * 2 - 1
CLS = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3)]
cls_perms = {c: [] for c in CLS}
for a in range(L):
    for b in range(L):
        if a == b == 0: continue
        ka, kb = min(a, L - a), min(b, L - b); cls_perms[(max(ka, kb), min(ka, kb))].append(np.array([site(x + a, y + b) for y in range(L) for x in range(L)]))
def l1_feats(S):
    out = np.empty((S.shape[0], 9))
    for j, c in enumerate(CLS):
        acc = np.zeros(S.shape[0])
        for p in cls_perms[c]: acc += (S * S[:, p]).sum(1)
        out[:, j] = acc / (36.0 * len(cls_perms[c]))
    return out
def lncosh_sum(S, WA=None, bb=None):
    """sum over 576 images of ln cosh(b + a_g), S (R,36) +-1 float64 -> (R, M)."""
    WA = WALL if WA is None else WA; bb = bt if bb is None else bb; R = S.shape[0]
    a = (S @ WA).reshape(R, 288, -1)
    tot = np.zeros((R, a.shape[2]))
    for sgn in (1.0, -1.0):
        u = np.abs(bb[None, None, :] + sgn * a)
        e = np.exp(-2.0 * u); np.log1p(e, out=e); u += e
        tot += u.sum(1)
    return tot - 576 * np.log(2.0)

FEAT = f'{OUT}/feat.npy'; DONE = f'{OUT}/feat_done.txt'; NC = 137
CH = 4096
def work(i0):
    i1 = min(D, i0 + CH); mm = np.load(FEAT, mmap_mode='r+'); S = bits(reps[i0:i1])
    out = np.empty((i1 - i0, NC));
    for k in range(0, i1 - i0, 128): out[k:k + 128, :M] = lncosh_sum(S[k:k + 128])
    out[:, M:] = l1_feats(S); mm[i0:i1] = (out - OFF).astype(np.float32); mm.flush(); return i0
OFF = None
if os.path.exists(f'{OUT}/off.npy'): OFF = np.load(f'{OUT}/off.npy')
else:
    S = bits(reps[:CH]); o = np.empty((CH, NC)); o[:, :M] = lncosh_sum(S); o[:, M:] = l1_feats(S); OFF = o.mean(0); np.save(f'{OUT}/off.npy', OFF)

if BENCH:
    # invariance test: random reps under a random group element and a flip give the same features; broken (one image dropped) differs
    rg = np.random.default_rng(5); idx = rg.integers(0, D, 16); S = bits(reps[idx]); h0 = lncosh_sum(S)
    dev = 0
    for g in rg.integers(0, 288, 4):
        dev = max(dev, np.abs(lncosh_sum(S[:, GRP[g]]) - h0).max()); dev = max(dev, np.abs(lncosh_sum(-S) - h0).max())
    log(f'invariance max dev {dev:.2e}; magnitude {np.abs(h0).max():.1f}')
    a = (S @ WALL).reshape(16, 288, -1); u = np.abs(bt + a); brk = (u + np.log1p(np.exp(-2 * u))).sum(1) - 288 * np.log(2)
    log(f'broken (drop flip images) dev {np.abs(brk - h0).max():.2e}')
    Sb = bits(reps[:CH * 2]); t = time.time(); [lncosh_sum(Sb[k:k + 128]) for k in range(0, 1024, 128)]; dt = (time.time() - t) / 1024
    log(f'one core: {dt * 1e3:.2f} ms/rep (128 features) -> all reps, 1 bank, {NW} workers: {dt * D / NW / 3600:.2f} h'); sys.exit(0)

if not os.path.exists(f'{OUT}/feat_complete'):
    if not os.path.exists(FEAT): np.lib.format.open_memmap(FEAT, mode='w+', dtype=np.float32, shape=(D, NC)).flush()
    done = set(int(x) for x in open(DONE).read().split()) if os.path.exists(DONE) else set()
    todo = [i for i in range(0, D, CH) if i not in done]; log(f'features: {len(todo)} of {(D + CH - 1) // CH} chunks to do, {NW} workers')
    with Pool(NW) as pool, open(DONE, 'a') as fh:
        for k, i0 in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            fh.write(f'{i0}\n'); fh.flush()
            if k % 100 == 0: log(f'PROGRESS features {k + 1}/{len(todo)}')
    open(f'{OUT}/feat_complete', 'w').write('1'); log('features complete')
if os.environ.get('TESTN_STAGE') == 'feat': sys.exit(0)
F = np.load(FEAT) if os.environ.get('TESTN_INRAM', '1') == '1' else np.load(FEAT, mmap_mode='r'); log('F loaded into RAM (mmap on Lustre thrashed: 0.8 MB/s page-ins)'); assert F.shape == (D, NC) and np.isfinite(F[:: 997]).all()

# ---------------- Gram
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r')
s1 = np.load(f'{Z}/s1.npy').astype(np.float64); assert s1.shape == (D,)
def norm_la(la): la = la - la.max(); return la - 0.5 * np.log((n * np.exp(2 * la)).sum())
lA = np.load(CR).astype(np.float64); fJz = np.load(f'{Z}/fJ.npy'); lA1 = lA + 3.9 * fJz
lphi2 = np.load(f'{SC}/ln_phi2.npy').astype(np.float64); lphi_pp = np.load(PHI2PP).astype(np.float64)
RT = np.stack([lphi_pp - lA, lphi2 - lA1, lphi2 - lA], 1)       # (i), (ii), (iii)
LP = [norm_la(lphi_pp), norm_la(lphi2)]; WSET = [0, 1, 1]
NCOL = NC + 3
GF = f'{OUT}/gram.npz'
def pair_iter():
    for i0 in range(0, D, RS):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
        viol = valid & (s1[i0:i1, None] * s1[tt] > 0); rr, kk = np.nonzero(viol); x = rr + i0; y = tt[rr, kk]
        yield i0, x, y, n[x] * 0.5 * HW[kk]
SUB = 600000
def gram_pass(cols_fn, ncol, wsets=(0, 1), ecols=None):
    """cols_fn(x, y) -> (m, ncol) float64 differences; returns G per weight set (+ D of e vectors if ecols given)."""
    Gs = [np.zeros((ncol, ncol)) for _ in wsets]; Dee = np.zeros((len(wsets), 0 if ecols is None else len(ecols))); W_ = np.zeros(len(wsets)); npair = 0
    for i0, x, y, base in pair_iter():
        for s0 in range(0, len(x), SUB):
            xs, ys, bs = x[s0:s0 + SUB], y[s0:s0 + SUB], base[s0:s0 + SUB]; dF = cols_fn(xs, ys); npair += len(xs)
            for q, ws in enumerate(wsets):
                w = bs * np.exp(LP[ws][xs] + LP[ws][ys]); W_[q] += w.sum(); sw = np.sqrt(w)[:, None]; B = dF * sw; Gs[q] += B.T @ B
                if ecols is not None:
                    for j, e in enumerate(ecols): d = e[xs] - e[ys]; Dee[q, j] += (w * d * d).sum()
        if (i0 // RS) % 40 == 0: log(f'PROGRESS gram pass {i0}/{D}')
    return Gs, Dee, W_, npair
def cols_main(x, y):
    out = np.empty((len(x), NCOL)); out[:, :NC] = F[x].astype(np.float64) - F[y]; out[:, NC:] = RT[x] - RT[y]; return out
if os.path.exists(GF):
    z = np.load(GF); G = [z['G0'], z['G1']]
else:
    NB = 4; Gs, _, W_, npair = gram_pass(cols_main, NCOL); G = Gs; np.savez(GF, G0=Gs[0], G1=Gs[1], W=W_, npair=npair); log(f'gram done: npair {npair} Wtot {W_}')
perm = np.random.default_rng(0).permutation(D)
PF = f'{OUT}/gram_perm.npz'
if os.path.exists(PF): GP = [np.load(PF)['G0'], np.load(PF)['G1']]
else:
    def cols_perm(x, y):
        out = np.empty((len(x), M + 3)); out[:, :M] = F[perm[x], :M].astype(np.float64) - F[perm[y], :M]; out[:, M:] = RT[x] - RT[y]; return out
    GP, _, _, _ = gram_pass(cols_perm, M + 3); np.savez(PF, G0=GP[0], G1=GP[1]); log('perm gram done')

def ls(Gm, idx, b, DRR):
    Gs = Gm[np.ix_(idx, idx)]; bb = Gm[idx, b]; sc = np.sqrt(np.diag(Gs)); sc[sc == 0] = 1
    c = np.linalg.lstsq(Gs / np.outer(sc, sc), bb / sc, rcond=1e-13)[0] / sc
    return c, float((c @ Gs @ c - 2 * c @ bb + DRR) / DRR)
res = dict(host=os.uname().nodename, sigma=SIGMA, seed=SEED, sign='s1 (pfaffian_z/s1.npy)', targets=['R1=lnphi\'\'-ln|A_s1|', 'R2=lnphi2-ln|A_1|', 'R3=lnphi2-ln|A_s1|'])
Mlist = [16, 32, 64, 128]; L1 = list(range(M, M + 9)); coefs = {}
for ti in range(3):
    Gm = G[WSET[ti]]; b = NC + ti; DRR = Gm[b, b]; r = res.setdefault(f'T{ti + 1}', {}); r['D_RR'] = DRR
    for m in Mlist:
        r[f'M{m}'] = ls(Gm, list(range(m)), b, DRR)[1]; c, e = ls(Gm, list(range(m)) + L1, b, DRR); r[f'M{m}+L1'] = e; coefs[(ti, m, 'b')] = ls(Gm, list(range(m)), b, DRR)[0]
    r['L1'] = ls(Gm, L1, b, DRR)[1]; r['ctl_R'] = ls(Gm, [b], b, DRR)[1]
    Gp = GP[WSET[ti]]; r['ctl_perm128'] = ls(Gp, list(range(M)), M + ti, DRR)[1]
    cb = coefs[(ti, 128, 'b')]; r['maxabs_c128'] = float(np.abs(cb).max())
json.dump(res, open(f'{OUT}/gram_result.json', 'w'), indent=1, default=float); log('Gram fits: ' + json.dumps(res, default=float))

# direct check of eps2 (M=128 bank) from the e-tables, and the combos sum c h (float64 from the float32 store) for grading
combo = np.empty((3, D)); sl = slice(0, M)
for i0 in range(0, D, RS):
    i1 = min(D, i0 + RS); blk = F[i0:i1].astype(np.float64)
    for ti in range(3): combo[ti, i0:i1] = blk[:, :M] @ coefs[(ti, 128, 'b')]
ecols = [combo[ti] - RT[:, ti] for ti in range(3)]
def cols_none(x, y): return np.empty((len(x), 0))
Gs, Dee, W_, _ = gram_pass(cols_none, 0, ecols=ecols)
for ti in range(3):
    r = res[f'T{ti + 1}']; r['M128_direct'] = float(Dee[WSET[ti], ti] / r['D_RR']); r['M128_gram'] = r['M128']
    # constant offset of the combination vs R*: the D-metric is blind to it; grading uses combo as is (constant normalised away by efn guide norm)
np.save(f'{OUT}/combo128.npy', combo); json.dump(res, open(f'{OUT}/gram_result.json', 'w'), indent=1, default=float)
log('DONE ' + json.dumps({k: res[k]['M128_direct'] for k in ('T1', 'T2', 'T3')}))
open(f'{OUT}/DONE', 'w').write('1')
