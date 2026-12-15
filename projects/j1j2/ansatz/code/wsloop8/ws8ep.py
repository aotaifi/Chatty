"""ws8ep.py OUT NPZ: existing-data diagnostics of e_perp at the stored psi_2 on the round-3 pool rows (ROWS=a.npz:b.npz, Born rows of psi_2, no new samples; same rows and walker split as r3/r2psi2).
e = E_L - E (E_L = H psi/psi of psi_2); e_perp = e - ridge regression of e on psi_2's 2016 log-derivatives (fit on train rows, best ridge by held-out R2), evaluated on all rows.
(i) R2 of e_perp on a two-body Jastrow basis: F_k = sum_{pairs in distance class k} sigma_i sigma_j (14 classes of the 8x8 torus, (a,b) = sorted minimal displacements, 0 <= b <= a <= 4);
(ii) share of sum e_perp^2 on the 10% of rows with the smallest |psi_2|^2/|t_3|^2 (= 1/(1+alpha_3 (E_L - E))^2, t_3 = (1 + alpha_3 (E_L - E)) psi_2) and, as a second key, the smallest |psi_2|^2; weights = 1 (rows are Born rows of psi_2; the fit loss weight w = 1/q ~ 1/psi_2^2 times the target error (alpha psi_2 e_perp)^2 is proportional to e_perp^2);
(iii) R2 of e_perp on 3000 random products O_a O_b (a <= b), ridge scan.  Known cases: targets built from the features (-> 1), permuted e_perp (-> 0)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8be
from ws8r2 import groups
BE = ws8be.backend(); log = W.log


def ridge_fit(Z, y, tr, he, lams):
    mo = Z[tr].mean(0); Zc = Z - mo[None]; yc = y - y[tr].mean(); G = Zc[tr].T @ Zc[tr]; b = Zc[tr].T @ yc[tr]; sc = np.trace(G) / G.shape[0]; out = {}; best = None
    for lam in lams:
        beta = np.linalg.solve(G + lam * sc * np.eye(G.shape[0]), b); pr = Zc @ beta
        r = lambda idx: float(1 - np.sum((yc[idx] - pr[idx]) ** 2) / np.sum(yc[idx] ** 2)); out[f'{lam:g}'] = dict(R2_train=r(tr), R2_held=r(he))
        if best is None or out[f'{lam:g}']['R2_held'] > out[best]['R2_held']: best = f'{lam:g}'
    return out, best, yc - (Zc @ np.linalg.solve(G + float(best) * sc * np.eye(G.shape[0]), b))


def main():
    OUT, NPZ = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(11); z = np.load(NPZ); f, c = np.array(z['f']), float(z['c']); ws, gs, off = [], [], 0
    for fn in os.environ['ROWS'].split(':'):
        r = np.load(fn); ws.append(r['rows']); gs.append(r['gid'] + off); off += int(r['gid'].max()) + 1
    w = np.concatenate(ws).astype(np.uint64); gid = np.concatenate(gs); tr, he = groups(gid); n = len(w)
    P, H = BE.hpsi(f, c, w); el = H / P; val, O = BE.logder(f, c, w, full=True); log(f'rows {n} train {len(tr)} held {len(he)}')
    res = dict(n_rows=int(n), n_train=int(len(tr)), n_held=int(len(he)), rows=os.environ['ROWS'], var_EL=float(el.var()))
    # baseline ridge regression on the 2016 log-derivatives: best ridge by held-out R2 (scan 1e-6..1e-1)
    base, bb, eperp = ridge_fit(O, el, tr, he, [1e-6, 1e-4, 1e-2, 1e-1]); res['baseline_R2'] = base; res['baseline_best_ridge'] = bb
    res['eperp_var_over_var_e'] = float(eperp.var() / el.var())
    # (i) Jastrow
    sig = S.unpack(w).astype(float); Lx = 8; cls = {}
    for i in range(64):
        for j in range(i + 1, 64):
            dx = abs(i % Lx - j % Lx); dy = abs(i // Lx - j // Lx); dx = min(dx, Lx - dx); dy = min(dy, Lx - dy); k = (max(dx, dy), min(dx, dy)); cls.setdefault(k, []).append((i, j))
    keys = sorted(cls); F = np.stack([np.sum(sig[:, [p[0] for p in cls[k]]] * sig[:, [p[1] for p in cls[k]]], 1) for k in keys], 1)
    lamsJ = [1e-8, 1e-6, 1e-4, 1e-2]; rJ, bJ, _ = ridge_fit(F, eperp, tr, he, lamsJ); res['jastrow'] = dict(classes=[list(k) for k in keys], npairs=[len(cls[k]) for k in keys], scan=rJ, best=bJ)
    kJ = rng.standard_normal(F.shape[1]); yk = (F - F[tr].mean(0)) @ kJ; res['jastrow_known_combination'] = ridge_fit(F, yk, tr, he, [1e-8])[0]; res['jastrow_permuted'] = ridge_fit(F, rng.permutation(eperp), tr, he, [lams for lams in (float(bJ),)])[0]
    # (ii) shares of sum e_perp^2
    alpha3 = float(os.environ.get('ALPHA3', '-0.13329865324313458')); E3 = float(os.environ.get('E3', '-31.91416')); key1 = 1.0 / (1 + alpha3 * (el - E3)) ** 2; key2 = np.abs(P) ** 2
    e2 = eperp ** 2; sh = {}
    for nm, key in (('psi2sq_over_t3sq', key1), ('psi2sq', key2)):
        for sub, idx in (('all', np.arange(n)), ('held', he)):
            o = idx[np.argsort(key[idx])][: max(1, len(idx) // 10)]; sh[f'{nm}_{sub}'] = float(e2[o].sum() / e2[idx].sum())
    res['share_smallest10pct'] = sh; res['share_note'] = 'weights 1 (Born rows of psi_2); expected share for a random 10% = 0.10'
    # (iii) products
    npair = 3000; a_ = rng.integers(0, S.NX, npair); b_ = rng.integers(0, S.NX, npair); sw = a_ > b_; a_[sw], b_[sw] = b_[sw].copy(), a_[sw].copy()
    Zp = O[:, a_] * O[:, b_]; lamsP = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]; rP, bP, _ = ridge_fit(Zp, eperp, tr, he, lamsP); res['products'] = dict(n_pairs=npair, scan=rP, best=bP)
    kP = rng.standard_normal(npair) * 0.01; ykp = (Zp - Zp[tr].mean(0)) @ kP; res['products_known_combination'] = ridge_fit(Zp, ykp, tr, he, [1e-4])[0]; res['products_permuted'] = ridge_fit(Zp, rng.permutation(eperp), tr, he, [float(bP)])[0]
    json.dump(res, open(os.path.join(OUT, 'ep.json'), 'w'), indent=1); log('EP DONE ' + json.dumps({k: res[k] for k in ('baseline_R2', 'jastrow', 'share_smallest10pct')}, default=float)[:1500])


if __name__ == '__main__': main()
