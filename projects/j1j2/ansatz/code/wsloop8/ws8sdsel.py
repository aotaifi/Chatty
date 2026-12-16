"""ws8sdsel.py OUT DAT START_NPZ: seed selection of GROWTH ROUND 4 on psi_3's own rows (existing code of ws8ep_bond.py, ws8seed.py; theory doc item 78/80).
Rows: 1024 Born walkers x 48 samples of the START state (fresh file DAT/rnd_r4_sel.npz, separate from the fit rows c0 and the (alpha, c) pool).  e = E_L - E (E_L = H psi/psi of the start, 1024 images),
O = its 2016 log-derivatives, Z = the 256 bond seeds z_b = P D_(Q_b f Q_b^T) / psi (ws8seed).  Features orthogonalised against 1 and O on TRAIN rows (ws8ep_iv.orth); target y = e - OLS projection on [1, O]
(train rows, ridge 1e-6 x trace/dim): the part of e the old directions cannot hold.  Greedy sequential b_k^2/K_kk on train rows (ws8ep_bond.greedy).  RIDGE NOTE: since the features are orthogonal to [1, O] on the train rows,
b_k = Z_k.y does not depend on the ridge of the O-regression (the in-span leftover of a ridge-1e-2 e_perp is orthogonal to every Z_k); checked by recomputing the order with the ep.json target (ridge 1e-2).
Outputs: OUT/sel_r4.json, OUT/seeds_bond16.npz (the 16 chosen bonds), OUT/seeds_null16.npz (16 random symmetric rank-2 changes R_j = u1 u2^T + u2 u1^T with ||R_j||_F = ||Delta f_{b_j}||_F of the chosen bond j; fixed seed)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8be, ws8rnd as RND
from ws8r2 import groups
from ws8ep import ridge_fit
from ws8ep_iv import orth
from ws8ep_bond import greedy, KS
import ws8sdlib as SD
BE = ws8be.backend(); log = W.log


def main():
    OUT, DAT, NPZ = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True); z = np.load(NPZ); f1 = np.array(z['f'], float); rng = np.random.default_rng(404)
    w, gid = RND.get_rows(DAT, 'rnd_r4_sel', f1, 1.0, 1024, 48, RND.BURN0, rng); w = np.ascontiguousarray(w, np.uint64); tr, he = groups(gid); n = len(w); log(f'sel rows {n} train {len(tr)} held {len(he)}')
    P, H = BE.hpsi(f1, 1.0, w); el = H / P; E = float(el.mean()); val, O = BE.logder(f1, 1.0, w, full=True); v2, Z = BE.zb(f1, w); assert np.allclose(np.abs(v2), np.abs(P), rtol=1e-9)
    chk = np.abs((-48.0 - 0.5 * (Z @ S.JB)) - el).max() / np.abs(el).max(); log(f'known identity max rel resid {chk:.2e}')
    e = el - el[tr].mean(); A = np.concatenate([np.ones((n, 1)), O], 1); G = A[tr].T @ A[tr]; sc = np.trace(G) / G.shape[0]; beta = np.linalg.solve(G + 1e-6 * sc * np.eye(G.shape[0]), A[tr].T @ el[tr]); y = el - A @ beta
    base, bb, eperp = ridge_fit(O, el, tr, he, [1e-6, 1e-4, 1e-2, 1e-1]); log('baseline R2 ' + json.dumps(base))
    Zo = orth(Z, O, tr); order, scores, out = greedy(Zo, y, tr, he, KS); order2, _, out2 = greedy(Zo, eperp, tr, he, KS)
    res = dict(n_rows=int(n), n_train=int(len(tr)), n_held=int(len(he)), E_mean_EL=E, EL_err=W.boot_chain(gid, lambda s: el[s].mean()), var_EL=float(el.var()), known_identity_max_rel=float(chk), baseline_R2=base,
               order_y=order[:64], order_eperp_ridge1e2=order2[:64], same_first16=bool(order[:16] == order2[:16]), overlap16=len(set(order[:16]) & set(order2[:16])),
               held_y={k: dict(held=v['held'], train=v['train'], best=v['best']) for k, v in out.items()}, held_eperp={k: dict(held=v['held'], train=v['train']) for k, v in out2.items()},
               chosen16=[dict(b=int(q), sites=[int(S.BI[q]), int(S.BJ[q])], type='J1' if q < 128 else 'J2') for q in order[:16]], scores16=scores[:16])
    sd = SD.Seeds('bond', bonds=[(int(S.BI[q]), int(S.BJ[q])) for q in order[:16]]); sd.to_npz(f'{OUT}/seeds_bond16.npz'); V, Wv = sd.vw(f1); nrm = np.array([np.sqrt(2 * (V[q] @ V[q]) * (Wv[q] @ Wv[q]) + 2 * (V[q] @ Wv[q]) ** 2) for q in range(16)])
    r2 = np.random.default_rng(2026); u1 = r2.standard_normal((16, 64)); u2 = r2.standard_normal((16, 64)); nr = np.sqrt(2 * (u1 * u1).sum(1) * (u2 * u2).sum(1) + 2 * (u1 * u2).sum(1) ** 2); u1 = u1 * (nrm / nr)[:, None]
    SD.Seeds('rand', u1=u1, u2=u2).to_npz(f'{OUT}/seeds_null16.npz'); res['dfb_norm_chosen'] = nrm.tolist(); json.dump(res, open(f'{OUT}/sel_r4.json', 'w'), indent=1, default=float)
    log('SEL DONE ' + json.dumps(dict(E=E, held16=out[16]['held'], train16=out[16]['train'], chosen=[int(q) for q in order[:16]], same_first16=res['same_first16'], overlap16=res['overlap16'])))


if __name__ == '__main__': main()
