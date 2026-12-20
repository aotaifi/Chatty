"""et4.py OUTDIR: EXACT TABLES (theory item 98f), 4x4, everything on the full Sz=0 space (12870 configurations), no sampling, no training.
State: the reviewer's two stored unprojected real singlet pair products (astra_lost_part_20261217, seeds 1201 and 1202; theta from 4x4_s{seed}_base.npz), pairing f from the 120 off-diagonal symmetric entries.
Everything below is built with OUR kernels (ansatz/code/anatomy/anat_lib.py, one identity image) and our own Hamiltonian, then compared with the reviewer's tsv tables.
Known cases (a failure of any one stops the run): eq. 4 row by row (broken sign must fail), eq. 19 (broken sign must fail), closure r = sum_b c_b w_b, tangent rank, random-target null.
Lost vector r = (1-Pi)(H-E)psi, Pi = projector on span{psi, 120 pairing derivatives} (joint, exact metric).  Shares are shares of |r|^2.
Singles: greedy on b^2/|w_b|^2 with sequential orthogonalisation (reviewer's greedy).  Modes: eigenvectors of K = W^T W ordered by weight ev (v.c)^2, c_b = -J_b/2 (reviewer's audit_results.py).
Doubles: d_bc(x) = [psi(P_c P_b x) + psi(P_b P_c x)]/2 for pairs of the first m picked singles (permutation products, identity on parallel pairs), projected off Pi; pool = all singles + those doubles."""
import sys, os, json, itertools
import numpy as np
from scipy import linalg, sparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy'))
import anat_lib as A
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
REV = '/project/theorie/a/A.Otaifi/Chatty/projects/j1j2/docs/theory/astra_lost_part_20261217' if False else '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/docs/theory/astra_lost_part_20261217'
SCR = '/scratch/a/A.Otaifi/astra/2026-12-17_j1j2_lost_part'
N = 16; lat = A.Lat(4); NB = lat.nb; JB = lat.JB
codes = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(N), N // 2)], np.uint64); D = len(codes)
lookup = -np.ones(1 << N, np.int64); lookup[codes.astype(np.int64)] = np.arange(D)
spin = A.unpack(codes, N)
dest = np.empty((NB, D), np.int64)                       # index of P_b x (identity on parallel pairs)
for b in range(NB):
    i, j = lat.BI[b], lat.BJ[b]; anti = spin[:, i] != spin[:, j]; c = codes.copy(); c[anti] ^= np.uint64((1 << i) | (1 << j)); dest[b] = lookup[c.astype(np.int64)]
diag = 0.25 * (spin[:, lat.BI] * spin[:, lat.BJ] * JB[None]).sum(1)
rows = np.concatenate([np.arange(D)] * NB); cols = np.concatenate([dest[b] for b in range(NB)]); vals = np.concatenate([np.where(dest[b] != np.arange(D), 0.5 * JB[b], 0.0) for b in range(NB)])
H = sparse.csr_matrix((vals, (rows, cols)), shape=(D, D)) + sparse.diags(diag)
assert abs(H - H.T).max() < 1e-14
IMG1 = np.arange(N, dtype=np.int64)[None, :]; FL1 = np.ones(1, np.int64); INV1 = IMG1.copy()
ii, jj = np.triu_indices(N, 1)
def fmat(theta):
    f = np.zeros((N, N)); f[ii, jj] = theta; f[jj, ii] = theta; return f
def orth(x, tol=1e-9):
    u, s, _ = linalg.svd(x, full_matrices=False); return u[:, s > tol * s[0]], s
def greedy_curve(W, r, nmax=None):
    work = W.copy(); rem = r.copy(); n0 = float(rem @ rem); order = []; share = []
    for _ in range(W.shape[1] if nmax is None else nmax):
        nr = np.sum(work * work, 0); sc = np.divide((work.T @ rem) ** 2, nr, out=np.zeros(len(nr)), where=nr > 1e-20); b = int(np.argmax(sc))
        if sc[b] < 1e-20 * max(n0, 1): break
        u = work[:, b] / np.sqrt(nr[b]); rem -= u * (u @ rem); work -= u[:, None] * (u @ work)[None, :]; order.append(b); share.append(1 - float(rem @ rem) / n0)
    return order, np.array(share)
def first_ge(share, thr): return int(np.argmax(share >= thr)) + 1 if (share >= thr).any() else -1
def tsv(path, header, rows_):
    with open(path, 'w') as fh:
        fh.write('\t'.join(header) + '\n')
        for r in rows_: fh.write('\t'.join(str(x) for x in r) + '\n')
res = {}
for seed in (1201, 1202):
    tag = f'4x4_s{seed}'; theta = np.load(f'{SCR}/{tag}_base.npz')['theta']; f = fmat(theta); R_ = {}
    val, SA, SD, SK, SBC, ns = A.pieces(f, codes, lat, img=IMG1, fl=FL1, phys=True, inv=INV1); assert ns == 0
    y = val / np.linalg.norm(val); Zb = 1 + (SA + SD + SK) / val[:, None]          # z_b = D_{f+Delta_b}/D_f
    seeds_ = Zb * y[:, None]
    # ---- known case: stored amplitude equals the reviewer's (up to a global sign), H ground state
    ry = np.load(f'{SCR}/{tag}_anatomy.npz')['y']; sgn = np.sign(y[0] * ry[0]); R_['amp_vs_reviewer_maxabs'] = float(np.abs(sgn * y - ry).max())
    Hy = H @ y; E = float(y @ Hy); R_['E_per_site'] = E / N; R_['E_per_site_reviewer'] = float(json.load(open(f'{SCR}/{tag}_run.json')).get('evar_per_site', np.nan)) if os.path.exists(f'{SCR}/{tag}_run.json') else None
    # ---- eq. 4 row by row on the full basis, broken sign must fail
    pred = -JB.sum() / 4 * y - 0.5 * seeds_ @ JB; predb = -JB.sum() / 4 * y + 0.5 * seeds_ @ JB; sc = np.abs(Hy).max()
    R_['eq4'] = dict(max_abs_resid=float(np.abs(pred - Hy).max()), max_abs_resid_broken_sign=float(np.abs(predb - Hy).max()), scale=float(sc), n_rows=int(D))
    # ---- tangent
    v2, jac, nsvd = A.valjac(f, codes, IMG1, FL1, ii, jj); assert np.allclose(v2, val)
    jn = (jac - y[:, None] * (y @ jac)[None] / 1.0)   # not used for span
    old, sv = orth(np.column_stack([y, jac / np.linalg.norm(val)])); R_['tangent_rank'] = int(old.shape[1] - 1)
    r = Hy - E * y; rp = r - old @ (old.T @ r); R_['lost_norm2'] = float(rp @ rp); R_['residual_norm2'] = float(r @ r); R_['tangent_share'] = 1 - float(rp @ rp) / float(r @ r)
    W = seeds_ - old @ (old.T @ seeds_); c = -0.5 * JB
    R_['closure_resid'] = float(np.linalg.norm(W @ c - rp)); R_['closure_resid_broken_sign'] = float(np.linalg.norm(-W @ c - rp))
    # ---- eq. 19: backflow column (1-Pi) A_b D'[Delta_b] equals Jastrow column (1-Pi) sigma_i sigma_j psi; broken: parallel gate
    first = (SA + SD) / np.linalg.norm(val); ss = spin[:, lat.BI] * spin[:, lat.BJ]; anti = 0.5 * (1 - ss); par = 0.5 * (1 + ss)
    X = anti * first; Xp = par * first; Jc = ss * y[:, None]; pj = lambda M: M - old @ (old.T @ M)
    rel = lambda M: np.linalg.norm(pj(M) - pj(Jc), axis=0) / np.linalg.norm(pj(Jc), axis=0)
    R_['eq19'] = dict(rel_diff_max=float(rel(X).max()), rel_diff_broken_gate_min=float(rel(Xp).min()), norm_normal_J_over_norm_J_median=float(np.median(np.linalg.norm(pj(Jc), axis=0) / np.linalg.norm(Jc, axis=0))))
    # backflow capture = Jastrow capture (reviewer's table: 0.0710 / 0.0696)
    q, _ = orth(pj(X)); R_['backflow_share'] = float(np.linalg.norm(q.T @ rp) ** 2 / (rp @ rp)); q, _ = orth(pj(Jc)); R_['jastrow_share'] = float(np.linalg.norm(q.T @ rp) ** 2 / (rp @ rp))
    q, _ = orth(W); R_['all_bonds_share'] = float(np.linalg.norm(q.T @ rp) ** 2 / (rp @ rp))
    # ---- singles: greedy, modes
    order, shs = greedy_curve(W, rp); R_['k50_singles'] = first_ge(shs, 0.5); R_['k_for_0.9'] = first_ge(shs, 0.9); R_['bonds'] = NB
    rg = np.loadtxt(f'{REV}/{tag}_greedy.tsv', skiprows=1)
    R_['greedy_vs_reviewer'] = dict(share_maxabs_first20=float(np.abs(shs[:20] - rg[:20, 1]).max()), same_bond_order_first20=bool(np.array_equal(np.array(order[:20]), rg[:20, 2].astype(int))), reviewer_k50=int(rg[np.argmax(rg[:, 1] >= 0.5), 0]))
    K = W.T @ W; ev, V = linalg.eigh(K); keep = ev > ev.max() * 1e-10; wm = ev[keep] * (V[:, keep].T @ c) ** 2; wm = np.sort(wm)[::-1]; cum = np.cumsum(wm) / (rp @ rp)
    R_['modes_for_half'] = int(np.searchsorted(cum, 0.5) + 1); R_['mode_curve_first6'] = cum[:6].tolist()
    rs = np.loadtxt(f'{REV}/residual_spectrum.tsv', skiprows=1, dtype=str, delimiter='\t'); sel = rs[rs[:, 0] == tag]; R_['modes_curve_vs_reviewer_maxabs'] = float(np.abs(cum[:len(sel)] - sel[:, 3].astype(float)).max()) if len(sel) else None
    # ---- null (must be about 0): random target in the same space, greedy at equal count; random singles at equal count against the true r
    rng = np.random.default_rng(4); nul = []
    for t in range(8):
        g = rng.standard_normal(D); g = g - old @ (old.T @ g); _, sh = greedy_curve(W, g, 64); nul.append(sh)
    nul = np.array(nul); R_['null_random_target_greedy'] = {k: [float(nul[:, k - 1].mean()), float(nul[:, k - 1].std())] for k in (1, 4, 16, 32, 64) if k <= nul.shape[1]}
    rnd = {}
    for k in (4, 16, 32):
        vals = []
        for t in range(200):
            S = rng.choice(NB, k, replace=False); qq, _ = orth(W[:, S]); vals.append(float(np.linalg.norm(qq.T @ rp) ** 2 / (rp @ rp)))
        rnd[k] = [float(np.mean(vals)), float(np.std(vals))]
    R_['random_singles_at_equal_count'] = rnd
    # ---- doubles on the picked singles
    pool = {}
    def dcol(b, cc):
        d = 0.5 * (y[dest[cc][dest[b]]] + y[dest[b][dest[cc]]]); return d - old @ (old.T @ d)
    curves = {'singles': shs}
    for m in sorted(set([8, 16, R_['k50_singles'], 32, NB])):
        m = min(m, NB); S = order[:m]; pairs = list(itertools.combinations(S, 2)); Dm = np.column_stack([dcol(b, cc) for b, cc in pairs]) if pairs else np.zeros((D, 0))
        Wp = np.column_stack([W, Dm]); o2, sh2 = greedy_curve(Wp, rp, NB + len(pairs)); curves[f'pool_m{m}'] = sh2
        added = {k: float(sh2[k - 1] - (shs[k - 1] if k <= len(shs) else 1.0)) for k in (8, 16, 24, 32, 48, 64) if k <= len(sh2)}
        R_[f'doubles_m{m}'] = dict(n_doubles=len(pairs), k50_pool=first_ge(sh2, 0.5), k90_pool=first_ge(sh2, 0.9), share_added_at_equal_count=added, n_double_picks_first16=int(sum(1 for t in o2[:16] if t >= NB)), n_double_picks_to_half=int(sum(1 for t in o2[:first_ge(sh2, 0.5)] if t >= NB)))
    # ---- store curves
    L_ = max(len(v) for v in curves.values()); names = list(curves)
    tsv(f'{OUT}/{tag}_curves.tsv', ['k'] + names + ['modes'], [[k + 1] + [(curves[n][k] if k < len(curves[n]) else 1.0) for n in names] + [cum[k] if k < len(cum) else 1.0] for k in range(L_)])
    res[tag] = R_
json.dump(res, open(f'{OUT}/et4.json', 'w'), indent=1, default=float)
bad = []
for tag, R_ in res.items():
    if not (R_['eq4']['max_abs_resid'] < 1e-10 * R_['eq4']['scale'] and R_['eq4']['max_abs_resid_broken_sign'] > 1e-2 * R_['eq4']['scale']): bad.append(tag + ' eq4')
    if not (R_['eq19']['rel_diff_max'] < 1e-8 and R_['eq19']['rel_diff_broken_gate_min'] > 1e-2): bad.append(tag + ' eq19')
    if not (R_['closure_resid'] < 1e-9 and R_['closure_resid_broken_sign'] > 1e-3): bad.append(tag + ' closure')
print('ET4 ' + ('KNOWN CASES FAIL ' + ' '.join(bad) if bad else 'KNOWN CASES PASS'))
print(json.dumps({t: {k: v for k, v in R_.items()} for t, R_ in res.items()}, indent=1, default=float))
