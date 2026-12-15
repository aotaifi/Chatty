"""ws8ep_bond.py OUT NPZ: BOND SEEDS 8x8 (item 78) on the stored psi_2 rows of r3 (existing rows; same ROWS, split and e_perp as ep.json; CPU only, no new samples).
Seeds z_b = [P D_(Q_b f Q_b^T)]/psi_2 for the 256 J1+J2 bonds (ws8seed.py), orthogonalised against 1 and the 2016 O_k on train rows (ws8ep_iv.orth), standardised by train std.
Known case: E_L psi = -(sum_b J_b/4) psi - (1/2) sum_b J_b z_b psi row by row; broken = exchange sign flipped.  Greedy selection by b_k^2/K_kk on train rows (sequential orthogonalisation);
held-out R2 of e_perp at k = 1, 2, 4, 16, 64, 256.  Null: 3 draws x 16 random symmetric rank-2 changes R = a (u1 u2^T + u2 u1^T) of f with ||R||_F = median_b ||Delta f_b||_F.  Descriptive: lattice-group invariance of f and the spread among symmetry-related bonds."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8be, ws8seed as SD
from ws8r2 import groups
from ws8ep import ridge_fit
from ws8ep_iv import orth
BE = ws8be.backend(); log = W.log
KS = [1, 2, 4, 16, 64, 256]; LAMS = [1e-8, 1e-6, 1e-4, 1e-2]


def r2h(Z, y, tr, he, lams=LAMS):
    scan, best, _ = ridge_fit(Z, y, tr, he, lams); return dict(scan=scan, best=best, held=scan[best]['R2_held'], train=scan[best]['R2_train'])


def greedy(Z, y, tr, he, ks):
    """sequential selection by b_k^2 / K_kk on train rows; Z is centred on train."""
    R = Z[tr].copy(); yr = y[tr] - y[tr].mean(); order = []; m = Z.shape[1]; used = np.zeros(m, bool); scores = []
    for step in range(m):
        K = (R ** 2).sum(0); b = R.T @ yr; sc = np.where((~used) & (K > 1e-12), b ** 2 / np.maximum(K, 1e-300), -1.0); k = int(np.argmax(sc)); order.append(k); used[k] = True; scores.append(float(sc[k]))
        q = R[:, k] / np.sqrt(K[k]); R -= np.outer(q, q @ R); R[:, k] = 0
        if step + 1 >= max(ks): break
    out = {}
    for kk in ks:
        if kk <= len(order): out[kk] = r2h(Z[:, order[:kk]], y, tr, he)
    return order, scores, out


def main():
    OUT, NPZ = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(78); z = np.load(NPZ); f, c = np.array(z['f']), float(z['c']); ws, gs, off = [], [], 0
    for fn in os.environ['ROWS'].split(':'):
        r = np.load(fn); ws.append(r['rows']); gs.append(r['gid'] + off); off += int(r['gid'].max()) + 1
    w = np.concatenate(ws).astype(np.uint64); gid = np.concatenate(gs); tr, he = groups(gid); n = len(w)
    # null changes of f
    nb_ = len(S.BI); dn = []
    for q in range(nb_):
        v = np.zeros(64); v[S.BI[q]] = 1; v[S.BJ[q]] = -1; ww = -f @ v - f[S.BI[q], S.BJ[q]] * v; dn.append(np.linalg.norm(np.outer(v, ww) + np.outer(ww, v)))
    dn = np.array(dn); target = float(np.median(dn)); nul = np.zeros((48, 2, 64))
    for q in range(48):
        u1, u2 = rng.standard_normal(64), rng.standard_normal(64); nr = np.sqrt(2 * (u1 @ u1) * (u2 @ u2) + 2 * (u1 @ u2) ** 2); a = target / nr; nul[q, 0] = a * u1; nul[q, 1] = u2
    cache = os.path.join(OUT, 'bond_cache.npz'); P, H = BE.hpsi(f, c, w); el = H / P
    if os.path.exists(cache):
        q = np.load(cache); Z, Zn, nsing = q['Z'], q['Zn'], int(q['nsing'])
    else:
        Z = np.zeros((n, nb_)); Zn = np.zeros((n, 48)); nsing = 0; step = 2048
        for a in range(0, n, step):
            v, zb, zn, ns = SD.seeds(f, w[a:a + step], nul); Z[a:a + step] = zb; Zn[a:a + step] = zn; nsing += ns
            assert np.allclose(v * c, P[a:a + step], rtol=1e-9), 'value mismatch'; log(f'seeds {a}/{n}')
        np.savez(cache, Z=Z, Zn=Zn, nsing=nsing)
    val, O = BE.logder(f, c, w, full=True); log(f'rows {n} train {len(tr)} held {len(he)}')
    base, bb, eperp = ridge_fit(O, el, tr, he, [1e-6, 1e-4, 1e-2, 1e-1]); log('baseline ' + json.dumps(base))
    res = dict(n_rows=int(n), n_train=int(len(tr)), n_held=int(len(he)), rows=os.environ['ROWS'], baseline_R2=base, nsing_images=int(nsing), dfb_norm=dict(median=target, min=float(dn.min()), max=float(dn.max())))
    # KNOWN CASE
    JB = S.JB; sJ = float(JB.sum()); pred = -sJ / 4 - 0.5 * (Z @ JB); rel = np.abs(pred - el) / np.abs(el)
    res['known'] = dict(sumJ=sJ, max_rel_resid=float(rel.max()), max_abs_resid=float(np.abs(pred - el).max()), median_rel=float(np.median(rel)), note='E_L psi = -(sum J/4) psi - 1/2 sum J_b z_b psi, E_L = H psi_2 / psi_2 from the stored 1024-image hpsi')
    e = el - el[tr].mean(); R2f = lambda p: float(1 - np.sum((e[he] - (p - el[tr].mean())[he]) ** 2) / np.sum(e[he] ** 2))
    brk = -sJ / 4 + 0.5 * (Z @ JB); res['broken'] = dict(max_rel_resid=float(np.abs(brk - el).max() / np.abs(el).max()), R2_held_fixed_formula_correct=R2f(pred), R2_held_fixed_formula_broken=R2f(brk))
    A = np.concatenate([Z, O], 1); res['all256_raw_plus_O_ridge'] = r2h(A, eperp, tr, he, [1e-12, 1e-10, 1e-8])
    Zo = orth(Z, O, tr); res['all256_orthogonalised'] = r2h(Zo, eperp, tr, he)
    # greedy
    order, scores, out = greedy(Zo, eperp, tr, he, KS); typ = lambda q: 'J1' if q < 128 else 'J2'
    dirn = lambda q: ['x', 'y'][q % 2] if q < 128 else ['d+', 'd-'][q % 2]   # bonds(): per site (x+1,y),(x,y+1) for J1 and (x+1,y+1),(x+1,y-1) for J2
    res['greedy'] = dict(order=order, scores=scores[:len(order)], held={k: v for k, v in out.items()}, first16=[dict(b=q, sites=[int(S.BI[q]), int(S.BJ[q])], type=typ(q), direction=dirn(q)) for q in order[:16]])
    # null
    nullr = []
    for d in range(3):
        Zd = orth(Zn[:, 16 * d:16 * d + 16], O, tr); od, sd, outd = greedy(Zd, eperp, tr, he, [1, 2, 4, 16]); nullr.append(dict(draw=d, held={k: v['held'] for k, v in outd.items()}, train={k: v['train'] for k, v in outd.items()}, full=outd[16]))
    res['null'] = nullr
    # descriptive
    perms = np.unique(S.IMG[: S.IMG.shape[0] // 2], axis=0); fa = np.zeros_like(f)
    for p in perms: fa += f[np.ix_(p, p)]
    fa /= len(perms); tp = [p for p in perms if (p[1] - p[0]) % 8 == 1 and (p[8] - p[0]) % 64 == 8 and p[0] // 8 >= 0 and (p[1] // 8 == p[0] // 8) and (p[8] % 8 == p[0] % 8)]; ft = np.zeros_like(f)
    for p in tp: ft += f[np.ix_(p, p)]
    ft /= max(len(tp), 1)
    res['invariance'] = dict(n_perms=int(len(perms)), rel_norm_f_minus_groupavg=float(np.linalg.norm(f - fa) / np.linalg.norm(f)), n_translations=int(len(tp)), rel_norm_f_minus_translation_avg=float(np.linalg.norm(f - ft) / np.linalg.norm(f)), rel_norm_groupavg_over_f=float(np.linalg.norm(fa) / np.linalg.norm(f)))
    single = np.array([r2h(Zo[:, [q]], eperp, tr, he, [1e-4])['held'] for q in range(nb_)]); mabs = np.abs(Z).mean(0); sp = {}
    groups_ = {'J1_all(128)': range(0, 128), 'J2_all(128)': range(128, 256), 'J1_x(64)': range(0, 128, 2), 'J1_y(64)': range(1, 128, 2), 'J2_d+(64)': range(128, 256, 2), 'J2_d-(64)': range(129, 256, 2)}
    for nm, ix in groups_.items():
        ix = list(ix); sp[nm] = dict(single_held_mean=float(single[ix].mean()), single_held_std=float(single[ix].std()), single_held_std_over_mean=float(single[ix].std() / abs(single[ix].mean())), absz_mean=float(mabs[ix].mean()), absz_std=float(mabs[ix].std()), absz_std_over_mean=float(mabs[ix].std() / mabs[ix].mean()))
    res['symmetry_spread'] = sp; res['single_seed_held'] = single.tolist(); res['mean_abs_z'] = mabs.tolist()
    json.dump(res, open(os.path.join(OUT, 'ep_bond.json'), 'w'), indent=1, default=float)
    log('KNOWN ' + json.dumps(res['known'])); log('BROKEN ' + json.dumps(res['broken'])); log('ALL256 raw+O ' + json.dumps({k: res['all256_raw_plus_O_ridge'][k] for k in ('best', 'held', 'train')}) + ' orth ' + json.dumps({k: res['all256_orthogonalised'][k] for k in ('best', 'held', 'train')}))
    log('GREEDY ' + json.dumps({k: (v['held'], v['train'], v['best']) for k, v in out.items()})); log('ORDER16 ' + json.dumps(res['greedy']['first16'])); log('NULL ' + json.dumps([{k: v for k, v in d.items() if k in ('held', 'train')} for d in nullr])); log('INV ' + json.dumps(res['invariance'])); log('SPREAD ' + json.dumps(sp)); log('EP_BOND DONE')


if __name__ == '__main__':
    if os.environ.get('POST'): print(json.dumps(post(sys.argv[1])['symmetry_spread'], indent=1)); print([(d['b'], d['type'], d['direction']) for d in json.load(open(os.path.join(sys.argv[1], 'ep_bond.json')))['greedy']['first16']])
    else: main()


def post(OUT):
    """recompute the direction labels and the symmetry-spread table from ep_bond.json (the first run labelled the J2 directions by index blocks; J2 bonds alternate d+ / d- per site)."""
    r = json.load(open(os.path.join(OUT, 'ep_bond.json'))); single = np.array(r['single_seed_held']); mabs = np.array(r['mean_abs_z']); sp = {}
    gr = {'J1_all(128)': range(0, 128), 'J2_all(128)': range(128, 256), 'J1_x(64)': range(0, 128, 2), 'J1_y(64)': range(1, 128, 2), 'J2_d+(64)': range(128, 256, 2), 'J2_d-(64)': range(129, 256, 2)}
    for nm, ix in gr.items():
        ix = list(ix); sp[nm] = dict(single_held_mean=float(single[ix].mean()), single_held_std=float(single[ix].std()), absz_mean=float(mabs[ix].mean()), absz_std=float(mabs[ix].std()), absz_std_over_mean=float(mabs[ix].std() / mabs[ix].mean()))
    r['symmetry_spread'] = sp
    for d in r['greedy']['first16']: q = d['b']; d['direction'] = ['x', 'y'][q % 2] if q < 128 else ['d+', 'd-'][q % 2]
    json.dump(r, open(os.path.join(OUT, 'ep_bond.json'), 'w'), indent=1); return r
