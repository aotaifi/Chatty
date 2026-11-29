"""jr_test.py: pre-registered Tests J and R (PLAN_pfaffian.md), CPU only.  usage: python3 jr_test.py OUTDIR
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
TAX0 = {k: json.load(open(f'{CP}/{k}/cx_c1.json'))['tax_0'] for k in COPIES}
# ---------------- Test J (no phi)
def efn(la, tag):
    r = B.efn(K, Vm, D0, n, la, tol=1e-10, maxit=300); log(f'  E_FN[{tag}] dE_site {r["dE_site"]:.8e} res {r["res"]:.1e} it {r["iters"]}'); return r
J = {}
for tg, p in COPIES.items():
    lA = norm_la(np.load(p)); a = B.guide(lA, n)            # floored 1e-15, normalised (as fn_solve)
    r0 = efn(lA, tg + ' A'); E = r0['E']; tax_A = r0['dE_site'] - B.NS * 0 - 9.85e-6
    ctl = dict(dE_site=r0['dE_site'], expected=9.85e-6 + TAX0[tg], rel=abs(r0['dE_site'] / (9.85e-6 + TAX0[tg]) - 1), res=r0['res'], it=r0['iters'])
    V = (Vm @ a) / a; den = D0 + V - E
    nneg = int((den <= 0).sum()); dmin = float(den.min())
    with np.errstate(divide='ignore', invalid='ignore'):
        Ap = (K @ (a * sn)) / sn / den
    band = (n * 0 + a * a) < 1e-11
    w = n * a * a; dbar = float((w[band] * den[band]).sum() / w[band].sum())
    rec = dict(control=ctl, den_nonpos=nneg, den_min=dmin, den_band_wmean=dbar, n_band=int(band.sum()), band_weight=float(w[band].sum()), tax_A=tax_A, arms={})
    log(f'{tg}: control {ctl}; den<=0: {nneg}, min {dmin:.6g}; band {band.sum()} orbits')
    arms = {'a': np.where(band, Ap, a), 'b': Ap.copy(),
            'broken': np.where(band, (K @ (a * sn)) / sn / dbar, a)}
    for nm, A2 in arms.items():
        nz = int((~(A2 > 0)).sum()); la2 = np.log(np.maximum(A2, 1e-300)); r = efn(la2, f'{tg} {nm}')
        tax = r['dE_site'] - 9.85e-6; rec['arms'][nm] = dict(dE_site=r['dE_site'], tax_0=tax, cut=1 - tax / tax_A, res=r['res'], it=r['iters'], n_zero_amp=nz)
        log(f'{tg} arm {nm}: tax_0 {tax:.4e} cut {1 - tax / tax_A:.4f}')
    J[tg] = rec; del V, den, Ap, arms
    json.dump(J, open(f'{OUT}/J.json', 'w'), indent=1)
log('J done')
# ---------------- Test R (phi = target_la of o2b round_1)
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
deep = p2 < 1e-11; dec = np.floor(np.log10(np.maximum(p2, 1e-300))).astype(int)
rng = np.random.default_rng(0); RR = {}
for tg, lA in LC.items():
    uA = np.exp(lA) * sn; e = lA - lphi
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = lA - np.log((K @ uA) / sn / (Dg - Ephi))
    c = cx[tg]; mk = deep & np.isfinite(rho) & np.isfinite(e) & (c > 0)
    def Rof(lab):
        d = lab[mk]; cm = c[mk]; ee = e[mk]; rh = rho[mk]; ud, inv = np.unique(d, return_inverse=True)
        sw_ = np.bincount(inv, weights=cm); m = np.bincount(inv, weights=cm * rh) / sw_
        return float((cm * (ee - m[inv]) ** 2).sum() / (cm * ee ** 2).sum()), {int(k): float(v) for k, v in zip(ud, m)}, {int(k): float(v) for k, v in zip(ud, sw_ / sw_.sum())}
    Rv, md, share = Rof(dec)
    perm = dec.copy(); idx = np.nonzero(mk)[0]; perm[idx] = dec[idx][rng.permutation(len(idx))]
    Rb, _, _ = Rof(perm)
    RR[tg] = dict(R=Rv, R_broken=Rb, m_d=md, c_share_decade=share, n_deep_used=int(mk.sum()), n_deep=int(deep.sum()), sum_c_deep_share=float(c[mk].sum() / c.sum()))
    log(f'{tg}: R {Rv:.4f} R_broken {Rb:.4f} m_d {md}')
json.dump(RR, open(f'{OUT}/R.json', 'w'), indent=1); log('DONE')
