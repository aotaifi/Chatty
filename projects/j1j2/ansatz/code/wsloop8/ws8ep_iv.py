"""ws8ep_iv.py OUT NPZ: item (iv), pair-function tangent directions with configuration-dependent weights, scored on e_perp of the stored psi_2 (existing rows, CPU only, no new samples).
Feature (d, mu) = sum_g sum_{pairs (a up, b down) of image g in class d} e_g det_g Finv_g[b, a] phi_mu(z_g; a, b) / psi(x)   (ws8feat.pp_feat; phi evaluated on each image configuration z_g).
Environments: mu 0 = E1(a), 1 = E1(b), 2 = E1(a) E1(b) (E1(a) = sum_{c nn of a} z_a z_c); 3-5 the same with next-nearest (diagonal) neighbours.  Classes: 33 classes of +-d (primary, 33 classes; directed d and -d summed), 14 point-group classes (secondary).
Features are orthogonalised against 1 and the 2016 O_k on the TRAIN rows (ridge 1e-8 x trace/dim), standardised by train std, then ridge-scanned against e_perp (same e_perp, rows and split as ep.json).
Sets: (a) mu 0-2; (b) mu 0-5; (c) all six restricted to classes with Euclidean distance <= 2.  Rows: all rows; and the 10% of rows with the smallest |psi_2|^2 (train and held rows of that subset only).
Null: phi_mu = random +-1 per (x, a, b, mu) (hash, fixed seed), same pipeline and counts.  Known: target built from the orthogonalised features (-> 1), permuted e_perp (-> 0)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8be, ws8feat as FE
from ws8r2 import groups
from ws8ep import ridge_fit
BE = ws8be.backend(); log = W.log
LAMS = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def aggregate(Fd, mode):
    """Fd (n, 63*6) -> classes. returns (n, ncls*6) and the list of class keys (dx, dy)."""
    K = FE.KEYS; Fd = Fd.reshape(len(Fd), 63, 6)
    if mode == 'pm':
        keys = []; idx = {}
        for q, (dx, dy) in enumerate(K):
            k = min((dx, dy), ((-dx) % 8, (-dy) % 8)); idx.setdefault(k, []).append(q)
    else:
        idx = {}
        for q, (dx, dy) in enumerate(K):
            ax = min(dx, 8 - dx); ay = min(dy, 8 - dy); idx.setdefault((max(ax, ay), min(ax, ay)), []).append(q)
    keys = sorted(idx); out = np.stack([Fd[:, idx[k], :].sum(1) for k in keys], 1).reshape(len(Fd), -1)
    return out, keys


def dist(k):
    ax = min(k[0], 8 - k[0]); ay = min(k[1], 8 - k[1]); return float(np.hypot(ax, ay))


def orth(Z, O, tr):
    """residual of Z after regression on [1, O] fitted on train rows; standardised by train std."""
    A = np.concatenate([np.ones((len(Z), 1)), O], 1); G = A[tr].T @ A[tr]; sc = np.trace(G) / G.shape[0]
    B = np.linalg.solve(G + 1e-8 * sc * np.eye(G.shape[0]), A[tr].T @ Z[tr]); R = Z - A @ B; R = R - R[tr].mean(0); sd = R[tr].std(0); sd[sd < 1e-12] = 1.0
    return R / sd


def score(Z, y, tr, he, rng, tag):
    scan, best, _ = ridge_fit(Z, y, tr, he, LAMS)
    kv = rng.standard_normal(Z.shape[1]); yk = (Z - Z[tr].mean(0)) @ kv
    known = ridge_fit(Z, yk, tr, he, [1e-6])[0]; perm = ridge_fit(Z, rng.permutation(y), tr, he, LAMS)[1:2]
    pscan = ridge_fit(Z, rng.permutation(y), tr, he, LAMS)[0]
    return dict(n_features=int(Z.shape[1]), scan=scan, best=best, held_best=scan[best]['R2_held'], train_at_best=scan[best]['R2_train'], known_built_target=known, permuted_best_held=max(v['R2_held'] for v in pscan.values()))


def main():
    OUT, NPZ = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(17); z = np.load(NPZ); f, c = np.array(z['f']), float(z['c']); ws, gs, off = [], [], 0
    for fn in os.environ['ROWS'].split(':'):
        r = np.load(fn); ws.append(r['rows']); gs.append(r['gid'] + off); off += int(r['gid'].max()) + 1
    w = np.concatenate(ws).astype(np.uint64); gid = np.concatenate(gs); tr, he = groups(gid); n = len(w)
    P, H = BE.hpsi(f, c, w); el = H / P; val, O = BE.logder(f, c, w, full=True); log(f'rows {n} train {len(tr)} held {len(he)}')
    base, bb, eperp = ridge_fit(O, el, tr, he, [1e-6, 1e-4, 1e-2, 1e-1]); log('baseline ' + json.dumps(base))
    v2, Fd, Nd, nsing = None, None, None, 0
    cache = os.path.join(OUT, 'feat_cache.npz')
    if os.path.exists(cache):
        q = np.load(cache); Fd, Nd = q['F'], q['N']
    else:
        Fd = np.zeros((n, 63 * 6)); Nd = np.zeros((n, 63 * 6)); step = 2048
        for a in range(0, n, step):
            v, ft, nl, ns = FE.feats(f, w[a:a + step]); Fd[a:a + step] = ft / v[:, None]; Nd[a:a + step] = nl / v[:, None]; nsing += int(ns); log(f'feat {a}/{n}')
        np.savez(cache, F=Fd, N=Nd)
    res = dict(n_rows=int(n), n_train=int(len(tr)), n_held=int(len(he)), rows=os.environ['ROWS'], baseline_R2=base, nsing_images=int(nsing))
    sub = np.argsort(np.abs(P) ** 2)[: n // 10]; ins = np.zeros(n, bool); ins[sub] = True; trs = tr[ins[tr]]; hes = he[ins[he]]
    res['subset10'] = dict(n=int(len(sub)), n_train=int(len(trs)), n_held=int(len(hes)))
    for mode in ('pm', 'fold'):
        A, keys = aggregate(Fd, mode); B, _ = aggregate(Nd, mode); nc = len(keys); res[f'classes_{mode}'] = [list(k) for k in keys]
        near = [i for i, k in enumerate(keys) if dist(k) <= 2.0] if mode == 'pm' else [i for i, k in enumerate(keys) if dist(k) <= 2.0]
        def cols(mus, cl): return [i * 6 + m for i in cl for m in mus]
        sets = dict(a_nn_env_123=cols(range(3), range(nc)), b_all_six=cols(range(6), range(nc)), c_all_six_dist_le_2=cols(range(6), near))
        for sn, ci in sets.items():
            for rowname, (T, Hh) in (('all', (tr, he)), ('smallest10pct', (trs, hes))):
                Z = orth(A[:, ci], O, T); Zn = orth(B[:, ci], O, T)
                r = score(Z, eperp, T, Hh, rng, sn); rn = score(Zn, eperp, T, Hh, rng, sn + 'null')
                r['null_control'] = dict(scan=rn['scan'], held_best=rn['held_best'], train_at_best=rn['train_at_best'], best=rn['best'])
                res.setdefault(mode, {}).setdefault(sn, {})[rowname] = r
                log(f"{mode} {sn} {rowname}: nfeat {len(ci)} held {r['held_best']:.4f} (ridge {r['best']}) train {r['train_at_best']:.4f} | null held {rn['held_best']:.4f} train {rn['train_at_best']:.4f} | known {list(r['known_built_target'].values())[0]['R2_held']:.3f} perm {r['permuted_best_held']:.4f}")
    json.dump(res, open(os.path.join(OUT, 'ep_iv.json'), 'w'), indent=1); log('EP_IV DONE')


if __name__ == '__main__': main()
