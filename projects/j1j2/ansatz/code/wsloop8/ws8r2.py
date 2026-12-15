"""ws8r2.py OUT NPZ: R^2 of the regression of (E_loc - E) of the stored state on its own log-derivatives O_k = d ln phi / d x_k (2016 upper-triangle parameters of the symmetric f;
the scale direction is removed by centring), Born weights (rows sampled from phi), ridge scan, fit on train walkers, R^2 on held-out walkers (15%).
Known cases (psi_0, identity image, pool rows): y = a random combination of psi_0's own centred O_k (+ nothing) must give R^2 ~ 1; broken: y = permuted E_loc must give ~ 0.
usage: ws8r2.py OUT NPZ [--known]"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
import ws8be
BE = ws8be.backend()
import ppsum8lib as S
RIDGES = [1e-6, 1e-4, 1e-2]; log = W.log


def logder(f, c, codes, im):
    cc = np.ascontiguousarray(codes, np.uint64); val = np.empty(len(cc)); jac = np.empty((len(cc), S.NX))
    for a in range(0, len(cc), 4096):
        v, J, ns = S.pp_valjac(np.ascontiguousarray(f), cc[a:a + 4096], im[0], im[1], S.IU, S.JU); val[a:a + 4096] = v; jac[a:a + 4096] = J
    return val, jac / val[:, None]


def regress(O, y, train, held, ridges=RIDGES):
    mo = O[train].mean(0); Oc = O - mo[None]; yc = y - y[train].mean()
    G = Oc[train].T @ Oc[train]; b = Oc[train].T @ yc[train]; sc = np.trace(G) / G.shape[0]; out = {}
    for lam in ridges:
        beta = np.linalg.solve(G + lam * sc * np.eye(G.shape[0]), b)
        r = lambda idx: float(1 - np.sum((yc[idx] - Oc[idx] @ beta) ** 2) / np.sum(yc[idx] ** 2))
        out[f'{lam:g}'] = dict(R2_train=r(train), R2_held=r(held))
    return out


def groups(gid, frac=17):
    hold = (gid % 20) >= frac; return np.where(~hold)[0], np.where(hold)[0]


def main():
    OUT, NPZ = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(5); res = {}
    NW = int(os.environ.get('NW', '1024')); NS = int(os.environ.get('NS', '48'))
    if '--rows' in sys.argv:    # existing Born rows of the stored state (ROWS=a.npz:b.npz; keys rows, gid), no resampling
        z = np.load(NPZ); f, c = np.array(z['f']), float(z['c']); ws, gs, off = [], [], 0
        for fn in os.environ['ROWS'].split(':'):
            r = np.load(fn); ws.append(r['rows']); gs.append(r['gid'] + off); off += int(r['gid'].max()) + 1
        w = np.concatenate(ws).astype(np.uint64); gid = np.concatenate(gs); P, H = BE.hpsi(f, c, w); el = H / P; val, O = BE.logder(f, c, w, full=True); tr, he = groups(gid)
        res = dict(psi_R2=regress(O, el, tr, he), n_rows=int(len(w)), n_train=int(len(tr)), n_held=int(len(he)), var_EL=float(el.var()), rows_files=os.environ['ROWS'])
        beta = rng.standard_normal(S.NX) * 0.01; yk = (O - O[tr].mean(0)) @ beta
        res['known_combination'] = regress(O, yk, tr, he); res['broken_permuted_EL'] = regress(O, rng.permutation(el), tr, he)
        json.dump(res, open(os.path.join(OUT, 'r2_rows.json'), 'w'), indent=1); log('R2 DONE ' + json.dumps(res)); return
    words0, chain0 = W.pool_rows()
    if '--known' in sys.argv:
        st = W.Start(); sel = np.where(chain0 < 400)[0]; sel = sel[: NW * NS // 1]; w = words0[sel][: NW * NS]; gid = chain0[sel][: NW * NS]
        P, H = st.psi_h(w); y_true = H / P - np.mean(H / P)
        val, O = BE.logder(st.f, 1.0, w, full=False); tr, he = groups(gid)
        beta = rng.standard_normal(S.NX) * 0.01; yk = (O - O[tr].mean(0)) @ beta
        res['known_combination'] = regress(O, yk, tr, he); res['broken_permuted_EL'] = regress(O, rng.permutation(y_true), tr, he)
        res['psi0_EL_regression'] = regress(O, y_true, tr, he); res['n_rows'] = int(len(w))
    else:
        z = np.load(NPZ); f, c = np.array(z['f']), float(z['c'])
        wk = words0[rng.choice(np.where(chain0 >= 512)[0], NW, replace=False)]; rows = []; gid = []; cur = wk
        cur, acc, dr = BE.walk(f, c, cur, 100, rng)
        for s in range(NS):
            cur, acc, dr = BE.walk(f, c, cur, 4, rng); rows.append(cur.copy()); gid.append(np.arange(NW))
        w = np.concatenate(rows); gid = np.concatenate(gid); P, H = BE.hpsi(f, c, w); el = H / P
        val, O = BE.logder(f, c, w, full=True); tr, he = groups(gid)
        res['psi1_R2'] = regress(O, el, tr, he); res['n_rows'] = int(len(w)); res['n_train'] = int(len(tr)); res['n_held'] = int(len(he)); res['var_EL'] = float(el.var())
    json.dump(res, open(os.path.join(OUT, 'r2_known.json' if '--known' in sys.argv else 'r2_psi1.json'), 'w'), indent=1); log('R2 DONE ' + json.dumps(res))


if __name__ == '__main__': main()
