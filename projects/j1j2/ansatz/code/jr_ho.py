"""jr_ho.py: R addendum (held-out vs trained rho) (PLAN_pfaffian.md), CPU only.  usage: python3 jr_test.py OUTDIR
Reuses mj_split.py setup (g_1 hop, Dg, E of phi from pfaffian_mj/phi_u.npy) and bond_split (build, guide, efn, HW, tables)."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as B
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); log = B.log; R = {}
RUN = '/project/theorie/a/A.Otaifi/Chatty/runs/compress6/runs/o2b_17431886'
CP = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs'
COPIES = {f'c1_cplx_s{k}': f'{CP}/c1_cplx_s{k}/round_1/la_table.npy' for k in (1, 2, 3)}
ALPHA = -0.11787844532393324; E0 = B.E0; NS = 36
n = np.load(f'{B.CSRD}/norb.npy').astype(np.float64); s = np.load(B.S2).astype(np.float64); sn = np.sqrt(n); D = len(n)
K, Vm, D0 = B.build(n, s)
def norm_la(la):
    m = la.max(); a = np.exp(la - m); return la - m - 0.5 * np.log((n * a * a).sum())
# ---------------- R setup

a1 = np.load(f'{RUN}/round_0/la_table.npy'); lb = norm_la(a1); ab = np.exp(lb)
Vv = (Vm @ ab) / ab; W = (K @ (ab * sn)) / (ab * sn); EL = D0 + Vv - W; Eb = float((n * ab * ab * EL).sum()); del Vv, W
g = norm_la(lb + np.log(np.maximum(np.abs(1.0 + ALPHA * (EL - Eb)), 1e-30))); del EL, ab, a1
ag = B.guide(g, n); Dg = D0 + (Vm @ ag) / ag
Ephi = float(np.load('/scratch/a/A.Otaifi/ansatz_runs/pfaffian_mj/phi_u.npy', mmap_mode='r')[0]); log(f'E_phi (mj) {Ephi!r}')
lphi = norm_la(np.load(f'{RUN}/round_1/target_la.npy')); p2 = np.exp(2 * lphi)
LC = {t: norm_la(np.load(p)) for t, p in COPIES.items()}
cx = {t: np.zeros(D) for t in LC}
t1 = np.load(f'{B.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{B.TAB}/nb_J2.npy', mmap_mode='r'); RS = 65536
for i0 in range(0, D, RS):
    i1 = min(D, i0 + RS)
    t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
    viol = valid & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(viol); x = rr + i0; y = tt[rr, kk]; H = B.HW[kk]
    lpx, lpy = lphi[x], lphi[y]; sw = lpx > lpy
    ls_, ll_ = np.where(sw, lpy, lpx), np.where(sw, lpx, lpy); xs = np.where(sw, y, x)
    rs = np.exp(np.clip(ls_ - ll_, -300, 0))
    for tg, la in LC.items():
        cs_ = np.where(sw, la[y], la[x]); cl_ = np.where(sw, la[x], la[y]); r = np.exp(np.clip(cs_ - cl_, -300, 300))
        cx[tg] += np.bincount(xs, weights=H * np.exp(2 * ll_) * (r - rs) ** 2 / r * n[x] * 0.5, minlength=D)
log('cost pass done')

HO = (((np.arange(D, dtype=np.uint32) * np.uint32(2654435761)) >> np.uint32(7)) % np.uint32(5)) == 0   # cx_lib.py:78 Lab.HO
log(f'HO fraction {HO.mean():.4f}')
dec = np.floor(np.log10(np.maximum(p2, 1e-300))).astype(int); HR = {}; LIN = {}
for tg, lA in LC.items():
    uA = np.exp(lA) * sn
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = lA - np.log((K @ uA) / sn / (Dg - Ephi))
    c = cx[tg]; ok = np.isfinite(rho) & (c > 0); rec = {}
    for d in range(-13, -4):
        out = {}
        for nm, m in (('held', HO), ('train', ~HO)):
            mk = ok & (dec == d) & m; cs = c[mk].sum(); out[nm] = float((c[mk] * rho[mk]).sum() / cs) if cs > 0 else None; out['n_' + nm] = int(mk.sum())
        rec[d] = out
    e = lA - lphi; mf = ok & np.isfinite(e) & (p2 < 1e-9); cm = c[mf]; xx = lphi[mf]; yy = e[mf]
    xm = (cm * xx).sum() / cm.sum(); ym = (cm * yy).sum() / cm.sum(); b = (cm * (xx - xm) * (yy - ym)).sum() / (cm * (xx - xm) ** 2).sum(); a_ = ym - b * xm
    md_ = ok & np.isfinite(e) & (p2 < 1e-11); Rl = float((c[md_] * (e[md_] - a_ - b * lphi[md_]) ** 2).sum() / (c[md_] * e[md_] ** 2).sum())
    LIN[tg] = dict(a=float(a_), b=float(b), R_lin=Rl, n_fit=int(mf.sum())); log(f'{tg}: LIN {LIN[tg]}')
    HR[tg] = rec; log(f'{tg}: ' + ' '.join(f"d{d}: held {v['held']:.3f} train {v['train']:.3f}" for d, v in rec.items() if v['held'] is not None and v['train'] is not None))
json.dump(dict(HO=HR, LIN=LIN), open(f'{OUT}/HO.json', 'w'), indent=1); log('DONE')
