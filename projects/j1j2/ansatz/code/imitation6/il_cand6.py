"""il_cand6.py OUTDIR (env MODE=plainA|size|B, KAPPA=1): candidate pieces at exact 6x6 (design docs/designs/2026-12-23_candidate_pieces_6x6.md;
theory items 147b, 149c, 152b/d/e).  State: S6 start = /scratch/a/A.Otaifi/fnslope_pp_data/base.npz (fully A1-projected pair product, f_base.npy,
1296 f params, RBM off), the same state as il_special6.py.

(A) the network's real next enlargement = the growth rule used at 8x8 (item 78, round 4): an added projected pair product with bond-transposed
    pairing, S_b = sum_g e det (Q_b f Q_b^T)[U_g, D_g] (et6_lib.fused, 144 bonds).  Piece F_b = S_b / psi (A1 symmetric, NONZERO first slope, so the
    147b form psi''/psi does not apply).  The exact Gram of [val, Jac(1296), S_b(144), ..., r] over all orbit reps already exists
    (/scratch/a/A.Otaifi/exact_tables_6x6/G.npz, et6_pass.py on this state): S_E (raw and tangent-projected) of every bond copy comes from it at no
    cost (MODE=plainA).  S_F needs <S_b, psi L_B rho^2>, which is not in the Gram: a new pass of the fused kernel; MODE=size benchmarks it.
(B) Jastrow-type pieces as at 4x4: the 9 symmetric two-body classes and the 630 plain pairs s_i s_j on the sector representatives (the same
    definitions as fs_lib.Jast and the fs_pass moments), raw and projected out of the f tangent (moments_*.npz of fs_pass on this state).
Scores (centred in psi^2): S_E = 2 Cov_p(F, E_L); S_F = -<F, L_B rho^2>_p/<rho^2>_p; broken S_F: L_A in place of L_B; leading order (152b, rho_bar_b = 1,
D = 1): S_F_lo = -2 <F, L_B eta>_p, eta = rho/<rho>_p - 1; m = (S_E - S_F)/S_E; kappa_E = 2(<psi F|H - E|psi F>) (KAPPA=1, symmetric classes only),
G_var = S_E^2/(2 kappa_E).  Known case: zeta, eta, zeta - eta through the same accumulation kernel and formulas, against special_pieces.json.
Production kernels only: il_growthscore._dirichlet (L_A/L_B), symk6lib.Sector.Hv, fs_lib.Jast, et6_lib.fused (size benchmark)."""
import os, sys, json, time, glob
import numpy as np
from numba import njit, prange
OUT = os.path.abspath(sys.argv[1]); os.makedirs(OUT, exist_ok=True); MODE = os.environ.get('MODE', 'plainA')
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '..')
for d in ('symK6', 'fngrad', 'exacttables', 'anatomy'): sys.path.insert(0, os.path.join(CODE, d))
sys.path.insert(0, HERE)
T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:8.1f}s PROGRESS cand6', *a, flush=True)
DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; ET = '/scratch/a/A.Otaifi/exact_tables_6x6'
SPECIAL = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/special_pieces_6x6/special_pieces.json'
CUTS = (1e-8, 1e-10, 1e-12); CUT0 = 1e-10


def moments_fs():
    Mf = [np.load(f) for f in sorted(glob.glob(f'{FS}/moments_[0-9]*.npz'))]
    assert len(Mf) == 4, Mf
    return {k: sum(m[k] for m in Mf) for k in ('OO', 'O', 'g', 'nrm', 'OJs', 'OJp', 'Js', 'Jp', 'JsJs', 'JpJp', 'GJs', 'GJp', 'Gm', 'wtot')}


def pinv_apply(C, B, cut):
    ev, V = np.linalg.eigh(0.5 * (C + C.T)); keep = ev > cut * ev[-1]
    return V[:, keep] @ ((V[:, keep].T @ B) / ev[keep][:, None] if B.ndim == 2 else (V[:, keep].T @ B) / ev[keep]), int(keep.sum())


def tangent_from_G():
    """tangent quantities in the psi^2 metric from the exact Gram (orbit-rep pass of et6_pass.py on this state)."""
    z = np.load(f'{ET}/G.npz', allow_pickle=True); G = z['G']; lay = json.loads(str(z['layout']))
    v = lay['val']; J = slice(*lay['jac']); S = slice(*lay['S']); r = lay['r']; gvv = G[v, v]
    Om = G[J, v] / gvv; COO = G[J, J] / gvv - np.outer(Om, Om); SE_O = 2 * G[J, r] / gvv
    return G, lay, gvv, Om, COO, SE_O, dict(G_v_r_rel=float(G[v, r] / np.sqrt(gvv * G[r, r])), kappa0=float(z['kappa0']), stats=json.loads(str(z['stats'])))


# ------------------------------------------------------------------------------------------------------------------- (A) plain scores from the Gram
if MODE == 'plainA':
    import anat_lib as A
    lat = A.Lat(6); G, lay, gvv, Om, COO, SE_O, gchk = tangent_from_G(); S = slice(*lay['S']); J = slice(*lay['jac']); r = lay['r']; v = lay['val']
    mom = moments_fs(); nr = mom['nrm']; O2 = mom['O'] / nr; S2 = mom['OO'] / nr - np.outer(O2, O2)
    gchk['G_vs_fs_moments_S_rel'] = float(np.abs(S2 - COO).max() / np.abs(COO).max()); gchk['G_vs_fs_moments_O_rel'] = float(np.abs(O2 - Om).max() / np.abs(Om).max())
    Fm = G[S, v] / gvv; FF = G[S, S] / gvv - np.outer(Fm, Fm); var = np.diag(FF).copy(); SE = 2 * G[S, r] / gvv
    COF = G[J, S] / gvv - np.outer(Om, Fm)
    rows = []; proj = {}
    for cut in CUTS:
        B, nk = pinv_apply(COO, COF, cut)
        proj[cut] = dict(SE=SE - B.T @ SE_O, var=var - np.einsum('kb,kb->b', COF, B), nkeep=nk)
    for b in range(lat.nb):
        P0 = proj[CUT0]
        rows.append(dict(bond=b, i=int(lat.BI[b]), j=int(lat.BJ[b]), J=float(lat.JB[b]), mean_F=float(Fm[b]), var_F=float(var[b]), S_E_raw=float(SE[b]),
                         score_raw=float(SE[b] / np.sqrt(var[b])), var_perp=float(P0['var'][b]), tangent_share=float(1 - P0['var'][b] / var[b]),
                         S_E_perp=float(P0['SE'][b]), score_perp=float(P0['SE'][b] / np.sqrt(P0['var'][b])),
                         S_E_perp_cut_spread=float(max(abs(proj[c]['SE'][b] - P0['SE'][b]) for c in CUTS) / abs(P0['SE'][b]))))
    order = sorted(range(lat.nb), key=lambda b: -abs(rows[b]['score_perp']))
    # symmetry classes of the bond copies are not degenerate (f is not symmetric); report how many distinct values
    out = dict(state='S6 start (fnslope_pp base.npz / f_base.npy)', gram_checks=gchk, nkeep={str(c): proj[c]['nkeep'] for c in CUTS}, cut_used=CUT0,
               S_E_in_form_norm=float(np.sqrt(SE_O @ pinv_apply(COO, SE_O, CUT0)[0])),
               ranking_perp=[rows[b]['bond'] for b in order], ranking_raw=sorted(range(lat.nb), key=lambda b: -abs(rows[b]['score_raw'])), rows=rows)
    json.dump(out, open(os.path.join(OUT, 'plainA.json'), 'w'), indent=1, default=float)
    log('DONE plainA', dict(gchk=gchk, top8_perp=[(rows[b]['bond'], rows[b]['J'], round(rows[b]['score_perp'], 6), round(rows[b]['score_raw'], 6)) for b in order[:8]]))
    sys.exit(0)

# ------------------------------------------------------------------------------------------------------------------- (A) size of the S_F pass
if MODE == 'size':
    import numba, anat_lib as A, et6_lib as E
    from anat_lib import _decode, _gj_inv
    @njit(parallel=True)
    def inv_only(f, codes, img, fl):
        K = codes.size; N = f.shape[0]; n = N // 2; val = np.zeros(K)
        for k in prange(K):
            U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1); s = 0.0
            for g in range(img.shape[0]):
                e = _decode(codes[k], img[g], fl[g], U, D)
                for a in range(n):
                    for b in range(n): F[a, b] = f[U[a], D[b]]
                s += e * _gj_inv(F, Fi, mp)
            val[k] = s
        return val
    f = np.load(f'{FS}/f_base.npy'); lat = A.Lat(6); MSb, PSb, MMb = E.bond_tables(lat); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); ids = np.load(f'{ET}/ids.npz')['ids']
    NB = int(os.environ.get('NBENCH', '300')); sel = np.sort(np.random.default_rng(0).choice(len(ids), NB, replace=False)); codes = np.ascontiguousarray(R[ids[sel]]).astype(np.uint64)
    Z = (np.zeros((0, 2, 4), np.int64), np.zeros((0, 2, 4), np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64))
    nt = numba.get_num_threads(); res = {}
    for K in (144, 8, 0):
        a, b_, c = MSb[:K].copy(), PSb[:K].copy(), MMb[:K].copy(); E.fused(f, codes[:2], lat.IMG, lat.FL, a, b_, c, *Z, 0)
        t = time.time(); E.fused(f, codes, lat.IMG, lat.FL, a, b_, c, *Z, 0); dt = time.time() - t
        res[f'fused_{K}_bonds'] = dict(s_per_row=dt / NB * nt, core_h_full_pass=dt / NB * nt * len(ids) / 3600)
    inv_only(f, codes[:2], lat.IMG, lat.FL); t = time.time(); inv_only(f, codes, lat.IMG, lat.FL); dt = time.time() - t
    res['inverse_only_floor'] = dict(s_per_row=dt / NB * nt, core_h_full_pass=dt / NB * nt * len(ids) / 3600)
    out = dict(host=os.uname()[1], threads=nt, load=os.getloadavg(), rows_benchmarked=NB, orbit_reps=int(len(ids)), images=int(lat.IMG.shape[0]), bench=res)
    json.dump(out, open(os.path.join(OUT, 'size_bench.json'), 'w'), indent=1, default=float); log('DONE size', out); sys.exit(0)

# ------------------------------------------------------------------------------------------------------------------- (B) + known case + broken
assert MODE == 'B', MODE
import fs_lib as FL
os.environ['MODE'] = 'lib'
_argv = sys.argv; sys.argv = [os.path.join(HERE, 'il_growthscore.py'), os.path.join(OUT, 'setup4x4')]
import il_growthscore as G
sys.argv = _argv
import symk6lib as S6
os.environ['MODE'] = 'B'
meta = json.load(open(f'{DAT}/meta.json')); E0 = float(meta['E0']); N = 36
n = np.load(f'{DAT}/n.npy').astype(np.float64); indptr = np.load(f'{DAT}/indptr.npy'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
geo = S6.Geo(6, 0.5); sec = S6.Sector(geo, np.empty(len(n), np.uint64)[:0], n, indptr, idx, None, E0); sec.D = len(n); sec.R = None; D = len(n)
log('tables', dict(D=D, nnz=int(indptr[-1])))
z = np.load(f'{FS}/base.npz'); psi = z['psi'].astype(np.float64); phi = z['phi'].astype(np.float64); del z
psi /= np.sqrt(np.sum(n * psi * psi)); phi = np.abs(phi); phi /= np.sqrt(np.sum(n * phi * phi))
s = np.where(psi >= 0, 1, -1).astype(np.int8); amin = np.maximum(np.abs(psi), 1e-15)
p = n * psi * psi; p /= p.sum()
rho = phi / amin; del phi; rb = float(np.sum(p * rho))
hv = np.load(f'{FS}/hv.npz'); EL = hv['gm0'].astype(np.float64); del hv
EL /= psi; E_var = float(np.sum(p * EL)); log('E_var', E_var, 'per site above E0', (E_var - E0) / N)
SUMS = os.path.join(OUT, 'piecesB_sums.npz'); HAVE = os.path.exists(SUMS)
def L(u, blocked):
    out = np.empty(D); G._dirichlet(indptr, idx, sec.J1h, sec.J2h, s, amin, np.ascontiguousarray(u, np.float64), blocked, out); return out
timing = {}
CK = os.environ.get('CAND6_CK', '/scratch/a/A.Otaifi/cand6_data'); os.makedirs(CK, exist_ok=True)   # 1 GB vectors kept so a kill (memory pressure) loses no pass
def Lck(name, ufun, blocked):
    fp = f'{CK}/{name}.npy'
    if not os.path.exists(fp):
        t = time.time(); v = L(ufun(), blocked); timing[name] = time.time() - t; np.save(fp + '.tmp.npy', v); os.replace(fp + '.tmp.npy', fp); del v; log(name, timing[name])
    return np.asarray(np.load(fp, mmap_mode='r'))
rho2m = float(np.sum(p * rho * rho))
if not HAVE:
    LBrho = Lck('L_B_rho', lambda: rho, True)
    LBrho2 = Lck('L_B_rho2', lambda: rho * rho, True)
    LArho2 = Lck('L_A_rho2', lambda: rho * rho, False)
    fz = f'{CK}/zeta.npy'
    if not os.path.exists(fz):
        gs = np.load(f'{DAT}/gs.npy').astype(np.float64); gs /= np.sqrt(np.sum(n * gs * gs)); gs *= np.sign(np.sum(n * gs * psi))
        zeta = gs / psi; del gs; zeta /= np.sum(p * zeta); zeta -= 1.0; np.save(fz + '.tmp.npy', zeta); os.replace(fz + '.tmp.npy', fz); del zeta
    zeta = np.asarray(np.load(fz, mmap_mode='r'))
    eta = rho / rb; eta -= 1.0
del amin

jast = FL.Jast(6); PI = jast.I.astype(np.int64); PJ = jast.J.astype(np.int64); PC = jast.cls.astype(np.int64); NCLS = jast.ncls; NPAIR = jast.npair


@njit(parallel=True, cache=True)
def _accum(R, p, T0_, T1_, T2_, T3_, X, PI, PJ, PC, ncls, nblk):
    """per block partial sums: A[col, t] = sum_x p_x T_t(x) col(x), t over (1, T0..T3); M = sum_x p_x c c^T over the small columns (X rows + classes).
    columns: X rows (extra vectors), ncls symmetric classes (sum of s_i s_j in the class), npair plain pairs s_i s_j (bit 1 = up)."""
    Dn = p.shape[0]; k = X.shape[0]; npair = PI.shape[0]; nsm = k + ncls; ncol = nsm + npair
    Ab = np.zeros((nblk, ncol, 5)); Mb = np.zeros((nblk, nsm, nsm))
    for b in prange(nblk):
        lo = b * Dn // nblk; hi = (b + 1) * Dn // nblk; sp = np.empty(36); c = np.empty(ncol); A = np.zeros((ncol, 5)); M = np.zeros((nsm, nsm))
        for x in range(lo, hi):
            code = R[x]
            for i in range(36): sp[i] = 2.0 * float((code >> np.uint64(i)) & np.uint64(1)) - 1.0
            for q in range(k): c[q] = X[q, x]
            for q in range(ncls): c[k + q] = 0.0
            for q in range(npair):
                v = sp[PI[q]] * sp[PJ[q]]; c[nsm + q] = v; c[k + PC[q]] += v
            w0 = p[x]; w1 = w0 * T0_[x]; w2 = w0 * T1_[x]; w3 = w0 * T2_[x]; w4 = w0 * T3_[x]
            for q in range(ncol):
                cq = c[q]; A[q, 0] += w0 * cq; A[q, 1] += w1 * cq; A[q, 2] += w2 * cq; A[q, 3] += w3 * cq; A[q, 4] += w4 * cq
            for q in range(nsm):
                for q2 in range(nsm): M[q, q2] += w0 * c[q] * c[q2]
        Ab[b] = A; Mb[b] = M
    return Ab, Mb


@njit(parallel=True, cache=True)
def _class_vec(R, PI, PJ, PC, cl, out):
    for x in prange(R.shape[0]):
        code = R[x]; acc = 0.0
        for q in range(PI.shape[0]):
            if PC[q] == cl:
                si = 2.0 * float((code >> np.uint64(PI[q])) & np.uint64(1)) - 1.0; sj = 2.0 * float((code >> np.uint64(PJ[q])) & np.uint64(1)) - 1.0
                acc += si * sj
        out[x] = acc


R = np.load(f'{DAT}/R.npy'); log('R loaded')
if not HAVE:
    X = np.ascontiguousarray(np.stack([zeta, eta]))
    _accum(R[:1000], p[:1000], EL[:1000], LBrho2[:1000], LArho2[:1000], LBrho[:1000], np.ascontiguousarray(X[:, :1000]), PI, PJ, PC, NCLS, 4)
    t = time.time(); Ab, Mb = _accum(R, p, EL, LBrho2, LArho2, LBrho, X, PI, PJ, PC, NCLS, 512); timing['accum'] = time.time() - t
    A_ = Ab.sum(0); M_ = Mb.sum(0); del Ab, Mb, X; log('accumulated', timing['accum'])
    Tm = [float(np.sum(p * T_)) for T_ in (EL, LBrho2, LArho2, LBrho)]   # target means (the L_B / L_A ones vanish up to round-off)
    np.savez(SUMS, A=A_, M=M_, Tm=np.array(Tm), rho2m=rho2m, rb=rb, timing=json.dumps(timing))
else:
    zs = np.load(SUMS); A_ = zs['A']; M_ = zs['M']; Tm = list(zs['Tm']); rho2m = float(zs['rho2m']); timing = json.loads(str(zs['timing'])); log('sums loaded', SUMS)
labels = ['zeta', 'eta'] + [f'Jsym{c}' for c in range(NCLS)] + [f'Jp{int(PI[q])}_{int(PJ[q])}' for q in range(NPAIR)]
def score_cols(A, Mdiag):
    """A (ncol,5) sums; returns per column dict (linear functionals, centred where needed)."""
    m = A[:, 0]; S_E = 2 * (A[:, 1] - m * Tm[0]); S_F = -(A[:, 2] - m * Tm[1]) / rho2m; S_Fb = -(A[:, 3] - m * Tm[2]) / rho2m; S_Flo = -2 * (A[:, 4] - m * Tm[3]) / rb
    return dict(mean=m, var=Mdiag - m * m, S_E=S_E, S_F=S_F, S_F_broken=S_Fb, S_F_lo=S_Flo)
nsm = 2 + NCLS; Mdiag = np.concatenate([np.diag(M_), np.ones(NPAIR)])
sc = score_cols(A_, Mdiag)
def row(i):
    d = {k: float(v[i]) for k, v in sc.items()}
    d.update(label=labels[i], m=(d['S_E'] - d['S_F']) / d['S_E'], m_broken=(d['S_E'] - d['S_F_broken']) / d['S_E'], m_lo=(d['S_E'] - d['S_F_lo']) / d['S_E'],
             lo_rel_err=(d['S_F_lo'] - d['S_F']) / d['S_F'], score=d['S_E'] / np.sqrt(d['var']) if d['var'] > 0 else float('nan'))
    return d
rows = [row(i) for i in range(len(labels))]
# known case: zeta, eta, zeta - eta (linear) against special_pieces.json
spj = json.load(open(SPECIAL))['pieces']; known = {}
lin = {'zeta': rows[0], 'eta': rows[1]}
lin['zeta_minus_eta'] = {k: rows[0][k] - rows[1][k] for k in ('S_E', 'S_F', 'S_F_broken', 'S_F_lo')}
for k_, r_ in lin.items():
    known[k_] = dict(S_E=r_['S_E'], S_F=r_['S_F'], S_F_broken=r_['S_F_broken'], S_F_lo=r_['S_F_lo'], m=(r_['S_E'] - r_['S_F']) / r_['S_E'],
                     m_lo=(r_['S_E'] - r_['S_F_lo']) / r_['S_E'], ref_S_E=spj[k_]['S_E'], ref_S_F=spj[k_]['S_F'],
                     rel_S_E=abs(r_['S_E'] / spj[k_]['S_E'] - 1), rel_S_F=abs(r_['S_F'] / spj[k_]['S_F'] - 1), rel_S_F_broken=abs(r_['S_F_broken'] / spj[k_]['S_F_broken'] - 1))
known['max_rel'] = max(max(v['rel_S_E'], v['rel_S_F']) for k_, v in known.items() if isinstance(v, dict))
known['PASS_1e-8'] = bool(known['max_rel'] < 1e-8)
log('known case', json.dumps(known, default=float))
# cross-check the Jastrow columns against the fs_pass moments (independent code: amplib g_true, orbit-rep pass)
mom = moments_fs(); nr = mom['nrm']
Jm_fs = np.concatenate([mom['Js'], mom['Jp']]) / nr; Jm_me = A_[2:, 0]
SF_fs = np.concatenate([mom['GJs'], mom['GJp']]) / nr      # sum n g_true psi J = -<J, L_B rho^2>_p/<rho^2>  (n g psi = -p L_B rho^2/<rho^2>)
xchk = dict(mean_J_rel=float(np.abs(Jm_fs - Jm_me).max() / np.abs(Jm_me).max()), S_F_vs_gtrue_rel=float(np.abs(SF_fs - sc['S_F'][2:]).max() / np.abs(sc['S_F'][2:]).max()),
            JsJs_rel=float(np.abs(mom['JsJs'] / nr - M_[2:, 2:]).max() / np.abs(M_[2:, 2:]).max()))
log('cross-check vs fs moments', xchk)
# tangent projection of the Jastrow pieces (f tangent, psi^2 metric): Cov(O,J) from fs moments, S_E[O] from the exact Gram, S_F[O] = g (fs moments)
_, _, gvv, Om, COO, SE_O, gchk = tangent_from_G(); O2 = mom['O'] / nr
COJ = np.concatenate([mom['OJs'], mom['OJp']], 1) / nr - np.outer(O2, Jm_fs)
SF_O = mom['g'] / nr
proj = {}
for cut in CUTS:
    B, nk = pinv_apply(COO, COJ, cut)
    proj[cut] = dict(S_E=sc['S_E'][2:] - B.T @ SE_O, S_F=sc['S_F'][2:] - B.T @ SF_O, var=sc['var'][2:] - np.einsum('kb,kb->b', COJ, B), nkeep=nk)
for q in range(len(labels) - 2):
    P0 = proj[CUT0]; d = rows[2 + q]
    d.update(S_E_perp=float(P0['S_E'][q]), S_F_perp=float(P0['S_F'][q]), var_perp=float(P0['var'][q]), m_perp=float((P0['S_E'][q] - P0['S_F'][q]) / P0['S_E'][q]),
             score_perp=float(P0['S_E'][q] / np.sqrt(P0['var'][q])), tangent_share=float(1 - P0['var'][q] / d['var']))
    d['m_perp_cut_spread'] = float(max(abs((proj[c]['S_E'][q] - proj[c]['S_F'][q]) / proj[c]['S_E'][q] - d['m_perp']) for c in CUTS))
res = dict(state='S6 start', energies=dict(E0=E0, E_var=E_var, rho2m=rho2m, rb=rb), known=known, cross_check_fs=xchk, gram_checks=gchk,
           nkeep={str(c): proj[c]['nkeep'] for c in CUTS}, cut_used=CUT0, timing_s=timing, rows=rows)
json.dump(res, open(os.path.join(OUT, 'piecesB.json'), 'w'), indent=1, default=float); log('written piecesB.json')

if os.environ.get('KAPPA', '0') == '1':
    for _v in ('LBrho', 'LBrho2', 'LArho2', 'zeta', 'eta'): globals().pop(_v, None)
    del rho
    sec.d0 = np.load(f'{DAT}/d0.npy'); kap = np.zeros((NCLS, NCLS)); jv = np.empty(D); mJ = sc['mean'][2:2 + NCLS]
    for d_ in range(NCLS):
        _class_vec(R, PI, PJ, PC, d_, jv); vpsi = psi * (jv - mJ[d_]); t = time.time(); h = sec.Hv(vpsi); timing[f'Hv_J{d_}'] = time.time() - t
        h -= E_var * vpsi; del vpsi
        for c_ in range(NCLS):
            _class_vec(R, PI, PJ, PC, c_, jv); kap[c_, d_] = 2 * float(np.sum(n * psi * (jv - mJ[c_]) * h))
        del h; log('kappa column', d_, kap[d_, d_], timing[f'Hv_J{d_}'])
    for c_ in range(NCLS):
        r_ = rows[2 + c_]; r_['kappa_E'] = float(kap[c_, c_]); r_['G_var'] = r_['S_E'] ** 2 / (2 * kap[c_, c_])
    res['kappa_sym_matrix'] = kap.tolist(); res['kappa_sym_asym_rel'] = float(np.abs(kap - kap.T).max() / np.abs(kap).max()); res['timing_s'] = timing
    json.dump(res, open(os.path.join(OUT, 'piecesB.json'), 'w'), indent=1, default=float); log('written piecesB.json with kappa')
log('DONE B', dict(wall_s=time.time() - T0))
