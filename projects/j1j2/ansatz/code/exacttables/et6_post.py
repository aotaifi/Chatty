"""et6_post.py: Gram-space analysis of the exact 6x6 pass (G.npz from et6_pass.py).  All shares are exact shares of |r_perp|^2 in the physical metric, r_perp = (1 - Pi)(H - E) psi,
Pi = projector on span{psi, 1296 pairing derivatives} (pseudo-inverse of the tangent Gram, relative cutoff CUT)."""
import json, sys, os
import numpy as np
CUT = 1e-10
def tidx(lay): return np.r_[0, np.arange(lay['jac'][0], lay['jac'][1])]
class Space:
    def __init__(s, G, lay, cut=CUT):
        s.G = G; s.lay = lay; s.T = tidx(lay); Gtt = G[np.ix_(s.T, s.T)]; sc = np.diag(Gtt).copy(); live = sc > 1e-24 * sc.max(); d = np.where(live, 1 / np.sqrt(np.where(live, sc, 1.0)), 0.0); s.n_dead = int((~live).sum()); C = Gtt * d[:, None] * d[None]; ev, V = np.linalg.eigh(C); keep = ev > cut * ev.max()
        s.live = live
        s.rank = int(keep.sum()); s.Pinv = (V[:, keep] / ev[keep]) @ V[:, keep].T * d[:, None] * d[None]; s.ev = ev
    def proj(s, a, b): return s.G[np.ix_(a, b)] - s.G[np.ix_(a, s.T)] @ s.Pinv @ s.G[np.ix_(s.T, b)]
def greedy_gram(Gp, t, rr, kmax, tol=1e-12):
    """greedy on b^2/K_kk with sequential orthogonalisation (ws8ep_bond / reviewer logic) in Gram space; returns order, share curve."""
    Gr = Gp.copy(); br = t.copy(); m = len(t); used = np.zeros(m, bool); order = []; share = []; rem = rr; scale = np.trace(Gp) / m
    for _ in range(min(kmax, m)):
        d = np.diag(Gr); sc = np.where(~used & (d > tol * scale), br ** 2 / np.maximum(d, 1e-300), -1.0); k = int(np.argmax(sc))
        if sc[k] <= 0: break
        order.append(k); used[k] = True; g = Gr[:, k].copy(); rem -= br[k] ** 2 / g[k]; br = br - g * br[k] / g[k]; Gr = Gr - np.outer(g, g) / g[k]; Gr[k, :] = 0; Gr[:, k] = 0; br[k] = 0; share.append(1 - rem / rr)
    return order, np.array(share)
def greedy_picks(G, lay, k):
    sp = Space(G, lay); S = np.arange(*lay['S']); r = np.array([lay['r']]); Gp = sp.proj(S, S); t = sp.proj(S, r)[:, 0]; rr = float(sp.proj(r, r)[0, 0])
    return [int(x) for x in greedy_gram(Gp, t, rr, k)[0]]
def share_subset(Gp, t, rr, idx):
    idx = list(idx); K = Gp[np.ix_(idx, idx)]; ev, V = np.linalg.eigh(K); keep = ev > 1e-12 * ev.max(); b = t[idx]; return float(((V[:, keep].T @ b) ** 2 / ev[keep]).sum() / rr)
def modes(K, c, rr_cc):
    ev, V = np.linalg.eigh(K); w = ev * (V.T @ c) ** 2; o = np.argsort(-w); w = w[o]; cum = np.cumsum(w) / w.sum()
    return dict(n_weight_gt_1em2=int((w / w.sum() > 1e-2).sum()), n_weight_gt_1em4=int((w / w.sum() > 1e-4).sum()), modes_for_half=int(np.searchsorted(cum, 0.5) + 1), cum_first10=cum[:10].tolist(), eig_top5=ev[::-1][:5].tolist(), eig_rank_1em10=int((ev > 1e-10 * ev.max()).sum()), total_over_rr=float(w.sum() / rr_cc))
def bond_perm(lat, g):
    key = {tuple(sorted((int(i), int(j)))): q for q, (i, j) in enumerate(zip(lat.BI, lat.BJ))}
    return np.array([key[tuple(sorted((int(g[i]), int(g[j]))))] for i, j in zip(lat.BI, lat.BJ)])
def analyze(Gfile, out, anat_dir):
    sys.path.insert(0, anat_dir); import anat_lib as A
    z = np.load(Gfile, allow_pickle=True); G = z['G']; lay = json.loads(str(z['layout'])); lat = A.Lat(6); NB = lat.nb; J = lat.JB; sp = Space(G, lay); res = dict(tangent_dead_columns=sp.n_dead, tangent_rank=sp.rank, tangent_dim=len(sp.T))
    S = np.arange(*lay['S']); r = np.array([lay['r']]); Gp = sp.proj(S, S); t = sp.proj(S, r)[:, 0]; rr = float(sp.proj(r, r)[0, 0]); c = -0.5 * J
    res['r_norm2_total'] = float(G[lay['r'], lay['r']]); res['lost_norm2'] = rr; res['tangent_share_of_r'] = 1 - rr / res['r_norm2_total']
    res['closure_rel_resid'] = float((rr - 2 * c @ t + c @ Gp @ c) / rr); res['closure_rel_resid_broken_sign'] = float((rr + 2 * c @ t + c @ Gp @ c) / rr)
    order, sh = greedy_gram(Gp, t, rr, NB); res['singles'] = dict(order=order, curve=sh.tolist(), k50=int(np.argmax(sh >= 0.5) + 1) if (sh >= .5).any() else -1, k90=int(np.argmax(sh >= .9) + 1) if (sh >= .9).any() else -1, all_bonds_share=float(sh[-1]))
    rng = np.random.default_rng(3); res['random_singles_at_equal_count'] = {k: [float(np.mean(v)), float(np.std(v))] for k in (4, 8, 16, 32, 64) for v in [[share_subset(Gp, t, rr, rng.choice(NB, k, replace=False)) for _ in range(200)]]}
    # null: random A1-symmetric Gaussian targets (the stored null columns), same projection, greedy from the real singles
    N0 = np.arange(*lay['null']); res['null_targets'] = []
    for q in N0:
        rq = np.array([q]); tq = sp.proj(S, rq)[:, 0]; rrq = float(sp.proj(rq, rq)[0, 0]); _, shq = greedy_gram(Gp, tq, rrq, 64); res['null_targets'].append(dict(share_at={k: float(shq[k - 1]) for k in (8, 16, 32, 64)}, projected_norm_over_raw=rrq / G[q, q]))
    # seed-frame modes
    res['seed_modes'] = modes(Gp, c, rr)
    # symmetry of the seed-frame K: commutators with the lattice generators acting on bonds
    gens = {'trans_x': lat.G[8], 'trans_y': lat.G[8 * 6], 'rot90': lat.G[2], 'refl': lat.G[1]}; comm = {}
    for nm, g in gens.items():
        p = bond_perm(lat, g); comm[nm] = dict(rel_comm=float(np.linalg.norm(Gp[np.ix_(p, p)] - Gp) / np.linalg.norm(Gp)), c_invariant=bool(np.allclose(c[p], c)))
    res['seed_K_commutators'] = comm
    # physical frame: class sums of seed bonds = class sums of physical bonds (exact), 2x2 problem
    cl = lat.cls; cl2 = (cl >= 2).astype(int); A_ = np.zeros((2, NB)); A_[0, cl2 == 0] = 1; A_[1, cl2 == 1] = 1; K2 = A_ @ Gp @ A_.T / 72.0; c2 = np.array([c[cl2 == 0].sum(), c[cl2 == 1].sum()]) / np.sqrt(72.0)
    res['physical_frame'] = modes(K2, c2, rr); res['physical_frame']['note'] = 'class sums of seed copies equal class sums of physical copies; at most 2 modes carry weight for a symmetric state'
    # doubles
    pairs = [tuple(p) for p in z['pairs']]; picks = [int(x) for x in z['picks']]; npair = len(pairs)
    if npair:
        D = np.arange(*lay['dbl']); P = np.r_[S, D]; Gq = sp.proj(P, P); tq = sp.proj(P, r)[:, 0]; o2, sh2 = greedy_gram(Gq, tq, rr, len(P)); res['pool_singles_plus_doubles'] = dict(curve=sh2.tolist(), k50=int(np.argmax(sh2 >= .5) + 1) if (sh2 >= .5).any() else -1, k90=int(np.argmax(sh2 >= .9) + 1) if (sh2 >= .9).any() else -1, n_double_picks_to_half=int(sum(1 for q in o2[:(int(np.argmax(sh2 >= .5)) + 1)] if q >= NB)))
        res['doubles_added_at_equal_count'] = {k: float(sh2[k - 1] - sh[k - 1]) for k in (4, 8, 16, 24, 32, 48, 64) if k <= len(sh2)}
        res['picks_used_for_doubles'] = picks[:int(round((1 + (1 + 8 * npair) ** .5) / 2))]; res['exact_greedy_first16'] = [int(x) for x in order[:16]]
        res['picks_match_exact_first_m'] = bool(set(res['picks_used_for_doubles']) == set(res['exact_greedy_first16'][:len(res['picks_used_for_doubles'])]))
        o3, sh3 = greedy_gram(sp.proj(D, D), sp.proj(D, r)[:, 0], rr, npair); res['doubles_only_curve'] = sh3.tolist()
    res['stats'] = json.loads(str(z['stats'])); json.dump(res, open(out, 'w'), indent=1, default=float); return res
if __name__ == '__main__':
    r = analyze(sys.argv[1], sys.argv[2], os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'anatomy'))
    print(json.dumps({k: v for k, v in r.items() if k not in ('singles', 'pool_singles_plus_doubles', 'doubles_only_curve')}, indent=1, default=float)); print('singles k50', r['singles']['k50'])
