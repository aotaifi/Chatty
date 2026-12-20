"""et6b_post.py DAT OUT A_RESULTS: Gram-space analysis of the exact 6x6 class-A backflow pass (GB.npy from et6b_pass.py).  Exact shares of |r_perp|^2 (physical metric), r_perp = (1 - Pi)(H - E) psi,
Pi = projector on span{psi, 1296 pairing derivatives}.  Greedy selection (sequential orthogonalisation) in Gram space on subsets of the dictionary by feature RANGE (RANGE2 = max over feature sites of min squared distance to the pair)."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from et6_post import greedy_gram as _gg_slow
def greedy_gram(Gp, t, rr, kmax, tol=1e-12):
    """same selection as et6_post.greedy_gram (max b^2/d with sequential orthogonalisation) by pivoted Cholesky: O(m k^2) instead of O(m^2 k)."""
    m = len(t); d = np.diag(Gp).copy(); b = t.copy(); scale = d.sum() / m; L = np.zeros((m, min(kmax, m))); used = np.zeros(m, bool); order = []; share = []; rem = rr
    for s_ in range(min(kmax, m)):
        sc = np.where(~used & (d > tol * scale), b ** 2 / np.maximum(d, 1e-300), -1.0); j = int(np.argmax(sc))
        if sc[j] <= 0: break
        l = (Gp[:, j] - L[:, :s_] @ L[j, :s_]) / np.sqrt(d[j]); L[:, s_] = l; rem -= b[j] ** 2 / d[j]; b = b - l * (b[j] / np.sqrt(d[j])); d = d - l * l; used[j] = True; d[j] = 0.0; order.append(j); share.append(1 - rem / rr)
    return order, np.array(share)
DAT, OUT, ARES = sys.argv[1], sys.argv[2], sys.argv[3]
G = np.load(f'{DAT}/GB.npy'); m = json.load(open(f'{DAT}/GB_meta.json')); lay = m['layout']; nT = m['nT']; R2 = np.array(m['RANGE2'])
X = np.arange(*lay['dict']); Tt = np.r_[lay['val'], np.arange(*lay['jac'])]; r = lay['r']; N0 = np.arange(*lay['null'])
Gtt = G[np.ix_(Tt, Tt)]; sc = np.diag(Gtt).copy(); live = sc > 1e-24 * sc.max(); d = np.where(live, 1 / np.sqrt(np.where(live, sc, 1.0)), 0.0)
ev, V = np.linalg.eigh(Gtt * d[:, None] * d[None]); keep = ev > 1e-10 * ev.max(); Pinv = (V[:, keep] / ev[keep]) @ V[:, keep].T * d[:, None] * d[None]
def proj(a, b): return G[np.ix_(a, b)] - G[np.ix_(a, Tt)] @ Pinv @ G[np.ix_(Tt, b)]
res = dict(tangent_rank=int(keep.sum()), tangent_dead_columns=int((~live).sum()), r_norm2_total=float(G[r, r]), rows=m['rows'], nsing=m['nsing'], kdev=m['kdev'])
rr = float(proj([r], [r])[0, 0]); res['lost_norm2'] = rr; res['tangent_share_of_r'] = 1 - rr / G[r, r]
Gp = proj(X, X); t = proj(X, [r])[:, 0]; dg = np.diag(Gp).copy()
def curve(cols, kmax=256):
    cols = np.array(cols); o, sh = greedy_gram(Gp[np.ix_(cols, cols)], t[cols], rr, kmax); return cols[o], sh
def at(sh, k): return float(sh[min(k, len(sh)) - 1]) if len(sh) else 0.0
sets = {'range<=1': R2 <= 1, 'range<=2': R2 <= 2, 'range<=4 (the 8x8 dictionary)': R2 <= 4, 'unrestricted': R2 >= 0}
res['sets'] = {}; picks_all = None
for nm, mask in sets.items():
    cols = np.flatnonzero(mask & (dg > 1e-24 * dg.max())); o, sh = curve(cols); res['sets'][nm] = dict(ncols=int(len(cols)), share_at={k: at(sh, k) for k in (1, 4, 16, 64, 256)}, curve=sh.tolist())
    if nm == 'unrestricted':
        picks_all = o; res['unrestricted_first64_range2_hist'] = {str(v): int((R2[o[:64]] == v).sum()) for v in sorted(set(R2[o[:64]].tolist()))}
        res['unrestricted_first64_frac_range<=1'] = float((R2[o[:64]] <= 1).mean()); res['unrestricted_first64_frac_range<=4'] = float((R2[o[:64]] <= 4).mean()); res['unrestricted_first256_frac_range<=4'] = float((R2[o[:256]] <= 4).mean())
# null targets (random in the same symmetry sector, orbit-rep functions), same joint projection, greedy from the real unrestricted dictionary
cols = np.flatnonzero(dg > 1e-24 * dg.max()); res['null'] = []
for q in N0:
    tq = proj(X, [q])[:, 0]; rrq = float(proj([q], [q])[0, 0]); o, sh = greedy_gram(Gp[np.ix_(cols, cols)], tq[cols], rrq, 256); res['null'].append(dict(share_at={k: at(sh, k) for k in (16, 64, 256)}, projected_over_raw=rrq / G[q, q]))
res['sector_dim_orbit_reps'] = m['rows']
# bond copies at the same counts (from item 3 pass A) and cross-check of the tangent block against A
try:
    a = json.load(open(ARES)); cur = a['singles']['curve']; res['bond_copies_seed'] = {k: float(cur[min(k, len(cur)) - 1]) for k in (16, 64, 144)}
    za = np.load('/scratch/a/A.Otaifi/exact_tables_6x6/G.npz', allow_pickle=True); GA = za['G']; la = json.loads(str(za['layout'])); TA = np.r_[0, np.arange(*la['jac'])]
    res['crosscheck_T_block_rel_diff_vs_A'] = float(np.abs(GA[np.ix_(TA, TA)] - Gtt).max() / np.abs(Gtt).max()); res['crosscheck_r_norm_rel_diff_vs_A'] = float(abs(GA[la['r'], la['r']] - G[r, r]) / G[r, r])
except Exception as e: res['bond_copies_error'] = repr(e)
np.savez_compressed(f'{DAT}/B_tangent_overlaps.npz', GxT=G[np.ix_(X, Tt)].astype(np.float32), Gxr=G[X, r], Gxx_diag=np.diag(G)[X])
json.dump(res, open(OUT, 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != 'sets'}, indent=1, default=float)); print({k: v['share_at'] for k, v in res['sets'].items()})
