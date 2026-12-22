"""et6e.py DAT RUN MODE  (MODE = bench | classes | moments | gram): item 'sixd_classes' at exact 6x6.  State chi = [1 + b1 (H1 - E1) + b2 (H2 - E2)] psi (item 109, as et6d), lost part of its second step r2 = (H - E_chi) chi
split by double-exchange class (definitions in et6e_lib.py).  Exchange-operator form: r2 = sum_{pairs} w_pair psi  +  S1 + S2  +  DG psi, with Hhat_i = H_i + c_i (P form), c_1 = 18, c_2 = 9:
   kappa = sum_i b_i (E_i + c_i),  Ehat_chi = E_chi + 27,   S_i = [(1 - kappa) - Ehat_chi b_i] Hhat_i psi,   DG = diag0 - Ehat_chi (1 - kappa),  diag0 = sum_b c_bb = 18 b1 + 4.5 b2 (a = b terms, P^2 = 1).
classes: pair class vectors at the A1 reps `ids` (memmap E_cls.npy, E_clsB.npy).  moments: sigma2, k3, <(H-E)^4> on the full sector.  gram: Gram of [tangent of chi (as et6d), r2, chi, S1, S2, DG, w_c, wB_c] -> E_gram.npy."""
import os, sys, json, time
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); sys.path.insert(0, HERE)
import symk6lib as S, et6e_lib as E
DAT, RUN, MODE = sys.argv[1:4]; T0 = time.time(); NBLK = 82
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS et6e', *a, flush=True)
SYM = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; AD = DAT
B1, B2 = -0.1912809966050037, -0.19457077472113452
meta = json.load(open(f'{SYM}/meta.json')); geo = S.Geo(meta['L'], 0.5); E0 = meta['E0']
n = np.load(f'{SYM}/n.npy'); R = np.load(f'{SYM}/R.npy'); D = len(R)
z = np.load(f'{AD}/ids.npz'); ids, osz = z['ids'], z['osz']; NR = len(ids)
cls, info = E.bond_info(geo); NCL = len(info); coef = E.coef_table(geo, np.array([B1, B2]))
CLS = f'{AD}/E_cls.npy'; CLSB = f'{AD}/E_clsB.npy'
def need_psi():
    psi = np.load(f'{FS}/base.npz')['psi']; nrm = float(np.sqrt(np.sum(n * psi * psi))); return psi / nrm, nrm
if MODE == 'bench' or MODE == 'classes':
    psi, nrm = need_psi(); CH = int(os.environ.get('ET6E_CHUNK', 1 << 20)); log('loaded; NR', NR, 'classes', NCL, 'norm', nrm)
    json.dump(dict(info=info, b=[B1, B2]), open(f'{RUN}/class_info.json', 'w'))
    if MODE == 'bench':
        m = int(os.environ.get('ET6E_BENCH', 20000)); sel = np.linspace(0, NR - m, 1, dtype=np.int64); o = np.zeros((m, NCL)); oB = np.zeros((m, NCL))
        E.class_vectors(R, psi, ids, 0, 64, geo.BI, geo.BJ, cls, coef, NCL, geo.tabT, geo.FULL, o[:64], oB[:64]); t = time.time()
        E.class_vectors(R, psi, ids, 0, m, geo.BI, geo.BJ, cls, coef, NCL, geo.tabT, geo.FULL, o, oB); dt = time.time() - t
        from numba import get_num_threads
        out = dict(rows=m, seconds=dt, threads=get_num_threads(), projected_core_h=dt * get_num_threads() * NR / m / 3600); log('BENCH', json.dumps(out)); sys.exit(0)
    if not os.path.exists(CLS):
        np.lib.format.open_memmap(CLS + '.tmp', 'w+', np.float64, (NR, NCL)); os.replace(CLS + '.tmp', CLS)
        np.lib.format.open_memmap(CLSB + '.tmp', 'w+', np.float64, (NR, NCL)); os.replace(CLSB + '.tmp', CLSB)
    mo = np.load(CLS, mmap_mode='r+'); moB = np.load(CLSB, mmap_mode='r+')
    for k, lo in enumerate(range(0, NR, CH)):
        mk = f'{RUN}/chunk_{k:03d}.done'
        if os.path.exists(mk): continue
        hi = min(NR, lo + CH); o = np.zeros((hi - lo, NCL)); oB = np.zeros((hi - lo, NCL))
        E.class_vectors(R, psi, ids, lo, hi, geo.BI, geo.BJ, cls, coef, NCL, geo.tabT, geo.FULL, o, oB)
        mo[lo:hi] = o; moB[lo:hi] = oB; mo.flush(); moB.flush(); open(mk, 'w').write('ok'); log('chunk', k, 'rows', lo, hi, 'done')
    log('CLASSES DONE'); sys.exit(0)
# ---------------------------------------------------------------- operators on the full sector (as et6d)
indptr = np.load(f'{SYM}/indptr.npy'); idx = np.load(f'{SYM}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, indptr, idx, np.load(f'{SYM}/d0.npy'), E0); nn = sec.n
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
d01 = np.empty(D); d02 = np.empty(D); diag_split(R, geo.BI, geo.BJ, geo.JB, geo.NB // 2, d01, d02)
J1h, J2h = sec.J1h, sec.J2h
def H(which, v):
    sec.J1h = J1h if which == 1 else 0.0; sec.J2h = J2h if which == 2 else 0.0
    off = sec.Hv(v) - sec.d0 * v; sec.J1h, sec.J2h = J1h, J2h
    return (d01 if which == 1 else d02) * v + off
dot = lambda a, b: float(np.sum(nn * a * b))
psi, nrm = need_psi(); log('loaded psi; norm', nrm)
H1p = H(1, psi); H2p = H(2, psi); E1 = dot(psi, H1p); E2 = dot(psi, H2p); k1 = H1p - E1 * psi; k2 = H2p - E2 * psi; chi = psi + B1 * k1 + B2 * k2
H1c = H(1, chi); H2c = H(2, chi); Hchi = H1c + H2c; Ech = dot(chi, Hchi) / dot(chi, chi); r = Hchi - Ech * chi
log('E1', E1, 'E2', E2, 'E_chi', Ech, '|r|^2', dot(r, r), '<chi|chi>', dot(chi, chi))
if MODE == 'moments':
    Hr = H(1, r) + H(2, r); w = Hr - Ech * r; nc = dot(chi, chi)
    m2 = dot(r, r) / nc; m3 = dot(r, w) / nc; m4 = dot(w, w) / nc; k4 = m4 - 3 * m2 ** 2
    phi = 2 * m2 / (2 * m2 + k4 / m2 - (m3 / m2) ** 2)
    # symmetric alternative: <(H-E)^3> = <chi|(H-E)^3|chi> = <r|(H-E)|r>; check <chi|(H-E)|chi> = 0
    res = dict(E_chi=Ech, E_chi_minus_E0_per_site=(Ech - E0) / 36, mean_dev_check=dot(chi, Hchi - Ech * chi) / nc, sigma2=m2, k3=m3, m4=m4, k4=k4, skew2=(m3 / m2) ** 2, phi_far=phi, phi_far_over_0p42=phi / 0.42,
               gap_like_k4_over_sigma2=k4 / m2, state_norm2=nc, E1=E1, E2=E2)
    json.dump(res, open(f'{RUN}/et6e_moments.json', 'w'), indent=1); log('MOMENTS', json.dumps(res)); sys.exit(0)
# ------------------------------------------------------------------ gram
c1, c2 = 18.0, 9.0; kap = B1 * (E1 + c1) + B2 * (E2 + c2); Eh = Ech + c1 + c2
cS1 = (1 - kap) - Eh * B1; cS2 = (1 - kap) - Eh * B2; cDG = 18 * B1 + 4.5 * B2 - Eh * (1 - kap)
pr = lambda v: v[ids]
Pp, Pk1, Pk2, Pr, Pchi = map(pr, (psi, k1, k2, r, chi)); PS1 = cS1 * (pr(H1p) + c1 * Pp); PS2 = cS2 * (pr(H2p) + c2 * Pp); PDG = cDG * Pp
W = nn[ids] * osz; kappa0 = json.load(open(f'{AD}/GB_meta.json'))['kappa0']; KEFF = kappa0 / nrm
dB = None
mo = np.load(CLS, mmap_mode='r'); moB = np.load(CLSB, mmap_mode='r')
# reconstruction check of r2 from the pieces (all rows, A1 reps)
rec = PS1 + PS2 + PDG + np.asarray(mo).sum(1); rn = float(np.sum(W * (rec - Pr) ** 2) / np.sum(W * Pr ** 2)); log('RECON rel^2 (sum of pieces vs r2 at ids)', rn)
f_flat = np.load(f'{FS}/f_base.npy').ravel(); npsi = dot(psi, psi); NC = 1296; Tpsi = np.zeros(NC); TH1 = np.zeros(NC); TH2 = np.zeros(NC); CH = 1 << 17
P1, P2 = pr(H1p), pr(H2p)
def rows(lo, hi): return np.concatenate([np.load(f'{AD}/T_blk_{ib:03d}.npy', mmap_mode='r')[lo:hi] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64) * KEFF
for lo in range(0, NR, CH):
    hi = min(NR, lo + CH); T = rows(lo, hi); w = W[lo:hi]
    Tpsi += (w * Pp[lo:hi]) @ T; TH1 += (w * P1[lo:hi]) @ T; TH2 += (w * P2[lo:hi]) @ T
dE1 = 2 * (TH1 - E1 * Tpsi) / npsi; dE2 = 2 * (TH2 - E2 * Tpsi) / npsi; e_a = B1 * dE1 + B2 * dE2; cc = B1 * E1 + B2 * E2
log('first streaming pass done'); NT = NC + 2; NX = NT + 5 + 2 * NCL; G = np.zeros((NX, NX))
for lo in range(0, NR, CH):
    hi = min(NR, lo + CH); T = rows(lo, hi); Y = np.concatenate([np.load(f'{AD}/Y_blk_{ib:03d}.npy', mmap_mode='r')[lo:hi] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64)
    X = np.concatenate([(1 - cc) * T + Y - Pp[lo:hi, None] * e_a[None], Pk1[lo:hi, None], Pk2[lo:hi, None], Pr[lo:hi, None], Pchi[lo:hi, None], PS1[lo:hi, None], PS2[lo:hi, None], PDG[lo:hi, None], np.asarray(mo[lo:hi]), np.asarray(moB[lo:hi])], 1) * np.sqrt(W[lo:hi])[:, None]
    G += X.T @ X
    if (lo // CH) % 20 == 0: log('gram rows', lo, NR)
np.savez(f'{RUN}/E_gram.npz', G=G, NC=NC, NCL=NCL, info=json.dumps(info), cS1=cS1, cS2=cS2, cDG=cDG, recon_rel2=rn, E1=E1, E2=E2, Ech=Ech, b=[B1, B2])
log('GRAM DONE')
