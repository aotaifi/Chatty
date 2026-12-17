"""ws8bf_score.py DAT OUT: stage 2 of ADAPTIVE BACKFLOW SCORE (item 92d); reads the stage-1 caches (existing psi_3 rows, no sampling, no training).
Lost vector y = (E_L - E) = (H - E) psi / psi (amplitude ratio on Born rows of psi_3 = the physical-norm inner product) with the OLD pairing tangent O (2016 log-derivatives) and a two-body
Jastrow (14 lattice-class sums of s_i s_j) projected out JOINTLY: ridge regression on [O, F_Jas] fitted on the train rows, residual e_perp on all rows (as ws8ep.ridge_fit); candidate columns are
orthogonalised against [1, O, F_Jas] on the train rows (ws8ep_iv.orth).  Greedy b_k^2/K_kk on train rows (ws8ep_bond.greedy logic, sequential orthogonalisation), zero-coefficient entry.
Held-out share R2_held = 1 - |y_he - pred|^2/|y_he|^2 of the ridge fit on the selected columns (coefficients from train rows only), error = bootstrap over held walkers (fixed coefficients)."""
import os, sys, json, time
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
from ws8r2 import groups
from ws8ep_iv import orth
log = W.log
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]; LAMS = [1e-8, 1e-6, 1e-4, 1e-2]


def ridge_pred(Z, y, tr, lams):
    mo = Z[tr].mean(0); Zc = Z - mo[None]; yc = y - y[tr].mean(); G = Zc[tr].T @ Zc[tr]; b = Zc[tr].T @ yc[tr]; sc = np.trace(G) / G.shape[0]
    return {lam: Zc @ np.linalg.solve(G + lam * sc * np.eye(G.shape[0]), b) for lam in lams}, yc


def r2(yc, pr, idx): return float(1 - np.sum((yc[idx] - pr[idx]) ** 2) / np.sum(yc[idx] ** 2))


def boot(yc, pr, he, gid, nb=200, seed=3):
    u = np.unique(gid[he]); grp = [he[gid[he] == g] for g in u]; rng = np.random.default_rng(seed)
    return float(np.std([r2(yc, pr, np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(nb)]))


def score(Z, y, tr, he, gid, lams=LAMS, err=True):
    prs, yc = ridge_pred(Z, y, tr, lams); held = {lam: r2(yc, prs[lam], he) for lam in lams}; best = max(held, key=held.get)
    out = dict(held_best=held[best], ridge_best=best, train_at_best=r2(yc, prs[best], tr), held_at_1em4=held[1e-4], train_at_1em4=r2(yc, prs[1e-4], tr))
    if err: out['err_best'] = boot(yc, prs[best], he, gid)
    return out


def greedy(Z, y, tr, order_len):
    R = Z[tr].copy(); yr = y[tr] - y[tr].mean(); m = Z.shape[1]; used = np.zeros(m, bool); order = []
    K = (R ** 2).sum(0); b = R.T @ yr
    for step in range(order_len):
        sc = np.where((~used) & (K > 1e-12), b ** 2 / np.maximum(K, 1e-300), -1.0); k = int(np.argmax(sc))
        if sc[k] < 0: break
        order.append(k); used[k] = True; q = R[:, k] / np.sqrt(K[k]); proj = q @ R; R -= np.outer(q, proj); R[:, k] = 0
        b = b - proj * (q @ yr); K = K - proj ** 2; K[k] = 0; b[k] = 0
        if (step + 1) % 32 == 0: K = (R ** 2).sum(0); b = R.T @ yr; K[used] = 0; b[used] = 0
    return order


def run_family(name, Z, y, tr, he, gid, ks=KS, err=True):
    order = greedy(Z, y, tr, max(ks)); out = {}
    for k in ks:
        if k <= len(order): out[k] = score(Z[:, order[:k]], y, tr, he, gid, err=err and k in (16, 64, 256))
    log(f'{name}: ' + ' '.join(f"k={k}: held {v['held_best']:.3f} train {v['train_at_best']:.3f}" for k, v in out.items() if k in (16, 64, 256)))
    return order, out


def main():
    DAT, OUT = sys.argv[1], sys.argv[2]
    q = np.load(f'{DAT}/base.npz'); P, H, O, Zb, Fj, gid = q['P'], q['H'], q['O'], q['Zb'], q['Fj'], q['gid']; el = H / P; n = len(P)
    tb = np.load(f'{DAT}/tables.npz'); D4of = tb['D4of']; nT = int(tb['nT'])
    DT = np.load(f'{DAT}/dict_T.npy', mmap_mode='r'); NT = np.load(f'{DAT}/null_T.npy', mmap_mode='r')
    res = dict(n_rows=int(n), nT=nT, nD4=int(tb['nD4']))
    splits = {'A': 17, 'B': 'B', 'C': 'C'}
    def split(tag):
        if tag == 'A': return groups(gid)
        m = {'B': (0, 3), 'C': (8, 11)}[tag]; he = np.where((gid % 20 >= m[0]) & (gid % 20 < m[1]))[0]; return np.setdiff1d(np.arange(n), he), he
    Zt_raw = np.array(DT); Zn_raw = np.array(NT)
    M = sp.csr_matrix((np.ones(nT), (np.arange(nT), D4of)), shape=(nT, int(tb['nD4'])))
    log('loaded')
    for tag in ('A', 'B', 'C'):
        tr, he = split(tag); r = dict(n_train=int(len(tr)), n_held=int(len(he)))
        O2 = np.concatenate([O, Fj], 1)
        # baseline: old tangent alone vs joint old tangent + Jastrow, ridge dependence
        base = {}
        for nm, A in (('old_only', O), ('old_plus_jastrow', O2)):
            prs, yc = ridge_pred(A, el, tr, [1e-6, 1e-4, 1e-2, 1e-1]); base[nm] = {str(l): dict(R2_train=r2(yc, p, tr), R2_held=r2(yc, p, he)) for l, p in prs.items()}
        r['baseline_R2'] = base
        prs, yc = ridge_pred(O2, el, tr, [1e-6, 1e-4, 1e-2, 1e-1]); lamsel = max(prs, key=lambda l: r2(yc, prs[l], he))
        targets = {f'ridge_{lamsel:g}': yc - prs[lamsel]}
        if tag == 'A':
            for l in (1e-4, 1e-1):
                if l != lamsel: targets[f'ridge_{l:g}'] = yc - prs[l]
        r['lost_vector'] = {k: dict(var_over_var_EL=float(v.var() / el.var()), norm2_held_over_train_per_row=float((v[he] ** 2).mean() / (v[tr] ** 2).mean())) for k, v in targets.items()}
        r['ridge_primary'] = lamsel; log(f'split {tag} target {list(targets)} base {base["old_plus_jastrow"]}')
        Zo_T = orth(Zt_raw, O2, tr); Zo_B = orth(Zb, O2, tr); Zo_N = orth(Zn_raw, O2, tr)
        Zo_D = orth(Zt_raw @ M.toarray(), O2, tr)
        fam = {}
        for tn, y in targets.items():
            fam[tn] = {}
            for nm, Zo in (('dict_T', Zo_T), ('dict_D4', Zo_D), ('bond_copies', Zo_B), ('null_greedy_T', Zo_N)):
                ks = [k for k in KS if k <= Zo.shape[1]]
                order, out = run_family(f'{tag}/{tn}/{nm}', Zo, y, tr, he, gid, ks, err=(tag == 'A'))
                fam[tn][nm] = dict(held={k: v for k, v in out.items()}, order=[int(o) for o in order[:64]])
            if tn == f'ridge_{lamsel:g}':
                rng = np.random.default_rng(7)
                for nm, Zo in (('null_random_cols_T', Zo_T), ('null_random_cols_D4', Zo_D)):
                    fam[tn][nm] = {}
                    for k in (16, 64, 256):
                        vals = [score(Zo[:, rng.choice(Zo.shape[1], k, replace=False)], y, tr, he, gid, err=False) for _ in range(5)]
                        fam[tn][nm][k] = dict(held_best_mean=float(np.mean([v['held_best'] for v in vals])), held_best_std=float(np.std([v['held_best'] for v in vals])), train_mean=float(np.mean([v['train_at_best'] for v in vals])))
                    log(f'{tag} {nm}: ' + json.dumps(fam[tn][nm]))
                if tag == 'A':   # pipeline known cases on the dictionary
                    rng = np.random.default_rng(11); cols = rng.choice(Zo_D.shape[1], 5, replace=False); yk = Zo_D[:, cols] @ rng.standard_normal(5) + 0.1 * rng.standard_normal(n)
                    ok, outk = run_family('KNOWN built-from-5-columns', Zo_D, yk, tr, he, gid, [5, 16], err=False)
                    yp = rng.permutation(y); op, outp = run_family('BROKEN permuted lost vector', Zo_D, yp, tr, he, gid, [16, 64, 256], err=False)
                    fam[tn]['known_built_5cols'] = dict(held={k: v['held_best'] for k, v in outk.items()}, recovered=int(len(set(ok[:5]) & set(cols.tolist()))))
                    fam[tn]['broken_permuted'] = {k: v['held_best'] for k, v in outp.items()}
                    # all columns, ridge scan (upper bound of the span)
                    fam[tn]['all_D4_cols_ridge'] = score(Zo_D, y, tr, he, gid, lams=[1e-4, 1e-2, 1.0], err=False)
        r['families'] = fam; res[f'split_{tag}'] = r
        json.dump(res, open(f'{OUT}/backflow_score.json', 'w'), indent=1, default=float)
    log('SCORE DONE')


if __name__ == '__main__': main()
