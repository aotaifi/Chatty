"""et4b.py OUTDIR [L]: EXACT TABLES items 1 and 2 at 4x4 (full Sz=0 space, 12870 rows, no sampling, no training), reviewer's unprojected pair products (seeds 1201, 1202).
Same dictionary as ws8bf (class A: local two-spin feature x pairing derivative, translation-tied; D4-tied variant), same propagator curvature columns as ws8pb (plain, u = 0.5, 1, 2, 4), run through the unchanged kernels at L = 4 with the identity image (shim_lib.py).
Lost vector r = (1-Pi)(H-E)psi, Pi = span{psi, 120 pairing derivatives, two-body Jastrow classes}, joint exact projection.  All shares are shares of |r|^2.
Known cases: tau = 0 amplitude equals the stored amplitude, finite differences of the curvature column, first derivative in tau lies in span{psi, tangent, Jastrow}, weights-swapped (broken) versions fail, eq. 19 at the bond level with its broken gate.
Nulls: random columns of the dictionary at equal count; greedy against random targets (projected the same way)."""
import sys, os, json, itertools, time
import numpy as np
from scipy import linalg, sparse
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]; L = int(sys.argv[2]) if len(sys.argv) > 2 else 4; os.makedirs(OUT, exist_ok=True)
import shim_lib; SH = shim_lib.make(L, True, os.path.join(OUT, f'shim_L{L}')); sys.path.insert(0, SH); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy'))
import ppsum8lib as S, ws8bf_lib as B, ws8pb_lib as P, anat_lib as A
SCR = '/scratch/a/A.Otaifi/astra/2026-12-17_j1j2_lost_part'; N = L * L; lat = A.Lat(L); NB = lat.nb; JB = lat.JB
codes = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), N // 2)], np.uint64); D = len(codes)
lookup = -np.ones(1 << N, np.int64); lookup[codes.astype(np.int64)] = np.arange(D); spin = A.unpack(codes, N)
dest = np.empty((NB, D), np.int64)
for b in range(NB):
    i, j = lat.BI[b], lat.BJ[b]; anti = spin[:, i] != spin[:, j]; c = codes.copy(); c[anti] ^= np.uint64((1 << i) | (1 << j)); dest[b] = lookup[c.astype(np.int64)]
diag = 0.25 * (spin[:, lat.BI] * spin[:, lat.BJ] * JB[None]).sum(1)
rows = np.concatenate([np.arange(D)] * NB); cols = np.concatenate([dest[b] for b in range(NB)]); vals = np.concatenate([np.where(dest[b] != np.arange(D), 0.5 * JB[b], 0.0) for b in range(NB)])
H = sparse.csr_matrix((vals, (rows, cols)), shape=(D, D)) + sparse.diags(diag)
ii, jj = np.triu_indices(N, 1)
def fmat(theta):
    f = np.zeros((N, N)); f[ii, jj] = theta; f[jj, ii] = theta; return f
def orth(x, tol=1e-9):
    u, s, _ = linalg.svd(x, full_matrices=False); return u[:, s > tol * s[0]]
def jast_cols(y):
    """two-body Jastrow: one column per D4 class of the minimal-image displacement, psi * sum_{pairs in class} s_i s_j"""
    cl = {}
    for i in range(N):
        for j in range(i + 1, N):
            dx = abs(i % L - j % L); dx = min(dx, L - dx); dy = abs(i // L - j // L); dy = min(dy, L - dy); cl.setdefault((max(dx, dy), min(dx, dy)), []).append((i, j))
    return np.stack([y * sum(spin[:, i] * spin[:, j] for i, j in v) for k, v in sorted(cl.items())], 1), len(cl)
def greedy(W, r, nmax):
    """sequential-orthogonalisation greedy on b^2/|w|^2 (ws8bf_score.greedy logic), exact vectors."""
    work = W.copy(); rem = r.copy(); n0 = float(rem @ rem); order = []; share = []
    for _ in range(min(nmax, W.shape[1])):
        nr = np.sum(work * work, 0); sc = np.divide((work.T @ rem) ** 2, nr, out=np.full(len(nr), -1.0), where=nr > 1e-14 * max(1.0, nr.max()))
        b = int(np.argmax(sc))
        if sc[b] <= 1e-22 * n0: break
        u = work[:, b] / np.sqrt(nr[b]); rem -= u * (u @ rem); work -= np.outer(u, u @ work); order.append(b); share.append(1 - float(rem @ rem) / n0)
    return order, np.array(share)
def share_of(Z, r):
    q = orth(Z); return float(np.linalg.norm(q.T @ r) ** 2 / (r @ r)) if q.shape[1] else 0.0
def s2_matrix():
    rr, cc, vv = [], [], []; dg = np.full(D, 3 * N / 4)
    for i in range(N):
        for j in range(i + 1, N):
            dg += 0.5 * spin[:, i] * spin[:, j]; an = np.flatnonzero(spin[:, i] != spin[:, j]); c2 = codes[an] ^ np.uint64((1 << i) | (1 << j))
            rr.extend(an); cc.extend(lookup[c2.astype(np.int64)]); vv.extend(np.ones(len(an)))
    return sparse.csr_matrix((vv, (rr, cc)), shape=(D, D)) + sparse.diags(dg)
S2 = s2_matrix()
def singlet(v):
    for s_ in range(1, N // 2 + 1): v = (S2 @ v - s_ * (s_ + 1) * v) / (-s_ * (s_ + 1))
    return v
SECTOR_DIM = D - (int(round(np.math.comb(N, N // 2 - 1))) if hasattr(np, 'math') else 0)
import math; SECTOR_DIM = math.comb(N, N // 2) - math.comb(N, N // 2 - 1)
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
tab = B.build_tables(); nT, nD4 = tab['nT'], tab['nD4']; D4of = tab['D4of']; M = sparse.csr_matrix((np.ones(nT), (np.arange(nT), D4of)), shape=(nT, nD4))
sp = P.specs(us_plain=(0.5, 1.0, 2.0, 4.0), us_env=()); cu = sp[0]; res = dict(L=L, nT=nT, nD4=nD4)
for seed in (1201, 1202):
    tag = f'{L}x{L}_s{seed}'; theta = np.load(f'{SCR}/{tag}_base.npz')['theta']; f = fmat(theta); R_ = {}; t0 = time.time()
    val, SA, SD, SK, SBC, ns = A.pieces(f, codes, lat, img=S.IMG, fl=S.FL, phys=True, inv=S.IMG); nrm = np.linalg.norm(val); y = val / nrm; Zb = (1 + (SA + SD + SK) / val[:, None]) * y[:, None]
    Hy = H @ y; E = float(y @ Hy); r0 = Hy - E * y
    _, jac, _ = A.valjac(f, codes, S.IMG, S.FL, ii, jj); Jc, ncl = jast_cols(y)
    Pi_only = orth(np.column_stack([y, jac / nrm])); Pi_J = orth(np.column_stack([y, jac / nrm, Jc])); R_['tangent_rank'] = int(Pi_only.shape[1] - 1); R_['jastrow_classes'] = ncl; R_['rank_with_jastrow'] = int(Pi_J.shape[1])
    pr = lambda Q, X: X - Q @ (Q.T @ X)
    rp = pr(Pi_J, r0); rpt = pr(Pi_only, r0); R_['lost_norm2_tangent_only'] = float(rpt @ rpt); R_['lost_norm2_tangent_plus_jastrow'] = float(rp @ rp); R_['jastrow_share_of_lost'] = 1 - float(rp @ rp) / float(rpt @ rpt)
    # ---- class A dictionary (amplitude level: sum_g e_g det * c_ab phi / |val|)
    v1, C, nsing = B.pp_dict(f, codes, S.IMG, S.FL, tab['itemcol'], tab['o1'], tab['o2'], tab['nit'], tab['SH'], tab['CLSD'], nT, 0, 12345); assert np.allclose(v1, val); C = C / nrm
    Cd = C @ M.toarray(); Zt = pr(Pi_J, C); Zd = pr(Pi_J, Cd); Zbp = pr(Pi_J, Zb); keepT = np.linalg.norm(Zt, axis=0) > 1e-9 * np.linalg.norm(C, axis=0).max()
    out = dict(); rng = np.random.default_rng(7)
    for nm, Z in (('dict_T', Zt), ('dict_D4', Zd), ('bond_copies', Zbp)):
        order, sh = greedy(Z, rp, 256); out[nm] = {k: float(sh[min(k, len(sh)) - 1]) for k in KS if len(sh) and k <= max(len(order), 1)}; out[nm + '_order16'] = [int(o) for o in order[:16]]; out[nm + '_ncols'] = int(Z.shape[1]); out[nm + '_nrank'] = int(orth(Z).shape[1])
        out[nm + '_curve'] = sh.tolist()
        if nm != 'bond_copies':
            rnd = {}
            for k in (16, 64):
                if k <= Z.shape[1]:
                    vv = [share_of(Z[:, rng.choice(Z.shape[1], k, replace=False)], rp) for _ in range(40)]; rnd[k] = [float(np.mean(vv)), float(np.std(vv))]
            out[nm + '_random_cols'] = rnd
            tg = []
            for t in range(6):
                g = pr(Pi_J, rng.standard_normal(D)); _, shn = greedy(Z, g, 64); tg.append(shn)
            out[nm + '_null_random_target_greedy'] = {k: [float(np.mean([s[min(k, len(s)) - 1] for s in tg])), float(np.std([s[min(k, len(s)) - 1] for s in tg]))] for k in (16, 64)}
        else:
            rnd = {}
            for k in (16, 32):
                if k <= Z.shape[1]: vv = [share_of(Z[:, rng.choice(Z.shape[1], k, replace=False)], rp) for _ in range(100)]; rnd[k] = [float(np.mean(vv)), float(np.std(vv))]
            out[nm + '_random_cols'] = rnd
    # in-sector null (item C): random target in the singlet sector (dimension SECTOR_DIM), passed through the same joint projection, greedy from the REAL dictionary
    g0 = singlet(rng.standard_normal(D)); out['sector_dim_singlet'] = SECTOR_DIM; out['check_singlet_S2_residual'] = float(np.linalg.norm(S2 @ singlet(rng.standard_normal(D))) / D ** 0.5); out['lost_vector_in_singlet_sector_resid'] = float(np.linalg.norm(S2 @ rp) / np.linalg.norm(rp))
    for nm, Z in (('dict_T', Zt), ('dict_D4', Zd), ('bond_copies', Zbp)):
        tg = []
        for t in range(8):
            g = pr(Pi_J, singlet(rng.standard_normal(D))); _, shn = greedy(Z, g, 64); tg.append(shn)
        out[nm + '_null_in_sector_greedy'] = {k: [float(np.mean([s_[min(k, len(s_)) - 1] for s_ in tg])), float(np.std([s_[min(k, len(s_)) - 1] for s_ in tg]))] for k in (16, 64) if k <= Z.shape[1]}
    out['all_dict_T_span'] = share_of(Zt, rp); out['all_dict_D4_span'] = share_of(Zd, rp); out['all_bonds_span'] = share_of(Zbp, rp)
    R_['class_A'] = out
    # ---- propagator curvature columns
    pv, C2, C1, nsg = P.pp_prop(f, codes, S.IMG, S.FL, *[x for x in (P.hop_tables()[0], P.hop_tables()[1], B.build_tables()['SH'], sp[3][0], sp[3][1], sp[3][2], cu, sp[1], 0)]); assert np.allclose(pv, val)
    C2 = C2 / nrm; C1 = C1 / nrm; Z2 = pr(Pi_J, C2); Z1 = pr(Pi_J, C1)
    pb = dict(single_u=[share_of(Z2[:, [c]], rp) for c in range(4)], u=[float(-np.log(x)) for x in cu], together_4=share_of(Z2, rp), curvature_norm_over_lost=[float(np.linalg.norm(Z2[:, c]) / np.linalg.norm(rp)) for c in range(4)],
              curvature_projected_norm_over_raw=[float(np.linalg.norm(Z2[:, c]) / np.linalg.norm(C2[:, c])) for c in range(4)])
    # known cases (dense reference, independent of the series kernel) on 6 rows
    ks = np.random.default_rng(95).choice(D, 6, replace=False); t0l = []; fdl = []
    for k in ks:
        code = int(codes[k])
        for col in (0, 1, 2, 3):
            u = -np.log(cu[col]); a0 = P.dense_amp(f, code, 0.0, u, None); t0l.append(abs(a0 / val[k] - 1))
            d = [(P.dense_amp(f, code, h, u, None) + P.dense_amp(f, code, -h, u, None) - 2 * a0) / h ** 2 for h in (0.004, 0.002)]; rich = (4 * d[1] - d[0]) / 3; ser = C2[k, col] * nrm; fdl.append(abs(rich - ser) / max(abs(ser), 1e-12 * np.abs(C2[:, col] * nrm).max()))
    kk = np.flatnonzero(np.abs(y) > np.median(np.abs(y)))[:6]   # rows away from nodes for the relative test
    pb['known'] = dict(tau0_amp_over_psi_minus_1_max=float(max(t0l)), fd_rel_err_max=float(max(fdl)))
    pvb, C2b, C1b, _ = P.pp_prop(f, codes, S.IMG, S.FL, P.hop_tables()[0], P.hop_tables()[1], B.build_tables()['SH'], sp[3][0], sp[3][1], sp[3][2], cu, sp[1], 1); C2b /= nrm; C1b /= nrm
    pb['known']['broken_weights_relchange_of_curvature_column_norm'] = [float(np.linalg.norm(C2b[:, c] - C2[:, c]) / np.linalg.norm(C2[:, c])) for c in range(4)]
    Q = Pi_J; pb['known']['first_derivative_in_span_rel_resid'] = [float(np.linalg.norm(pr(Q, C1[:, c])) / np.linalg.norm(C1[:, c])) for c in range(4)]; pb['known']['first_derivative_in_span_rel_resid_broken_weights'] = [float(np.linalg.norm(pr(Q, C1b[:, c])) / np.linalg.norm(C1b[:, c])) for c in range(4)]
    rndp = [share_of(pr(Pi_J, rng.standard_normal((D, 4))), rp) for _ in range(20)]; pb['null_4_random_vectors_share'] = [float(np.mean(rndp)), float(np.std(rndp))]
    R_['propagator'] = pb
    # ---- eq. 19 at 4x4 again with the kernel used here: (1-Pi) A_b D'[Delta_b] vs (1-Pi) sigma sigma psi
    first = (SA + SD) / nrm; ss = spin[:, lat.BI] * spin[:, lat.BJ]; anti = 0.5 * (1 - ss); par = 0.5 * (1 + ss); Jb = ss * y[:, None]
    rel = lambda X: np.linalg.norm(pr(Pi_only, X) - pr(Pi_only, Jb), axis=0) / np.linalg.norm(pr(Pi_only, Jb), axis=0)
    R_['eq19'] = dict(rel_diff_max=float(rel(anti * first).max()), rel_diff_broken_gate_min=float(rel(par * first).min()))
    R_['wall_s'] = time.time() - t0; res[tag] = R_
    print(tag, json.dumps({k: v for k, v in R_.items() if k != 'class_A'}, default=float), flush=True)
    print(tag, 'class A', json.dumps({k: v for k, v in out.items() if 'curve' not in k}, default=float), flush=True)
    np.savez(f'{OUT}/{tag}_curves.npz', **{k: np.array(v) for k, v in out.items() if k.endswith('_curve')})
json.dump(res, open(f'{OUT}/et4b.json', 'w'), indent=1, default=float)
bad = []
for tag, R_ in res.items():
    if not isinstance(R_, dict): continue
    k = R_['propagator']['known']
    if not (k['tau0_amp_over_psi_minus_1_max'] < 1e-9 and k['fd_rel_err_max'] < 1e-4): bad.append(tag + ' prop_tau0/fd')
    if not (min(k['broken_weights_relchange_of_curvature_column_norm']) > 1e-2): bad.append(tag + ' prop_broken_unchanged')
    # first derivative in tau: in span for the plain weights.  NOT used as a discriminator against the broken weights: at the 4x4 identity image both are exactly proportional to the same hop sum (only D-neighbours of an up site survive, with weight 1+omega or 2), so the broken residual is also ~1e-15 (recorded).
    if not (max(k['first_derivative_in_span_rel_resid']) < 1e-6): bad.append(tag + ' prop_first_derivative_in_span')
    if not (R_['eq19']['rel_diff_max'] < 1e-8 and R_['eq19']['rel_diff_broken_gate_min'] > 1e-2): bad.append(tag + ' eq19')
print('ET4B ' + ('KNOWN CASES FAIL ' + ' '.join(bad) if bad else 'KNOWN CASES PASS'))
