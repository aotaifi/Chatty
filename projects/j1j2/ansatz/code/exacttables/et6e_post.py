"""et6e_post.py RUN: from E_gram.npz (et6e gram) the lost-part split.  Projection and truncation exactly as et6d (scaled Gram eigen cut 1e-10).
Lost part of a vector v: (1 - Pi) v;  Lg(p, q) = <p|q> - <p|T> Pinv <T|q>.  Groups: near = classes with dmin2 <= TH (min squared torus distance between the endpoints of the two bonds; 0 = share a site, 1 = a bond end next to the other, 2 = diagonal neighbours ...)."""
import sys, json, numpy as np
RUN = sys.argv[1]; z = np.load(f'{RUN}/E_gram.npz'); G = z['G']; NC = int(z['NC']); NCL = int(z['NCL']); info = json.loads(str(z['info'])); NT = NC + 2
tg = np.arange(NT); rr, ci, iS1, iS2, iDG = NT, NT + 1, NT + 2, NT + 3, NT + 4; iw = NT + 5 + np.arange(NCL); iwB = NT + 5 + NCL + np.arange(NCL)
Gtt = G[np.ix_(tg, tg)]; sc = np.diag(Gtt).copy(); live = sc > 1e-24 * sc.max(); d = np.where(live, 1 / np.sqrt(np.where(live, sc, 1.0)), 0.0)
ev, V_ = np.linalg.eigh(Gtt * d[:, None] * d[None]); import os; CUT = float(os.environ.get("ET6E_CUT", "1e-10")); keep = ev > CUT * ev.max(); Pinv = (V_[:, keep] / ev[keep]) @ V_[:, keep].T * d[:, None] * d[None]
def Lg(P, Q): return G[np.ix_(P, Q)] - G[np.ix_(P, tg)] @ Pinv @ G[np.ix_(tg, Q)]
Lrr = float(Lg([rr], [rr])[0, 0]); Grr = G[rr, rr]; res = dict(tangent_share_second_step=1 - Lrr / Grr, rank=int(keep.sum()), r2_norm2=Grr, recon_rel2=float(z['recon_rel2']))
sing = [iS1, iS2, iDG]; allp = sing + list(iw); Lall = Lg(allp, allp); Lr = Lg(allp, [rr])[:, 0]
res['all_pieces_share_of_lost'] = float(Lr.sum() / Lrr); res['all_pieces_norm2_share'] = float(Lall.sum() / Lrr); res['containment_error'] = float(abs(Lr.sum() / Lrr - 1))
res['singles_diag_lost_share'] = float(Lg(sing, sing).sum() / Lrr); res['singles_diag_inside_tangent_check'] = [float(Lg([q], [q])[0, 0] / G[q, q]) for q in sing]
res['doubles_all_norm2_share'] = float(Lg(list(iw), list(iw)).sum() / Lrr)
dm = np.array([c['dmin2'] for c in info]); sz = np.array([c['size'] for c in info]); tp = [tuple(c['types']) for c in info]
Lww = Lg(list(iw), list(iw)); Lwr = Lg(list(iw), [rr])[:, 0]
def grp(mask):
    a = np.flatnonzero(mask); b = np.flatnonzero(~mask)
    near = Lww[np.ix_(a, a)].sum() / Lrr; far = Lww[np.ix_(b, b)].sum() / Lrr; cross = 2 * Lww[np.ix_(a, b)].sum() / Lrr
    return dict(near=float(near), far=float(far), cross_2x=float(cross), sum=float(near + far + cross), near_proj=float(Lwr[a].sum() / Lrr), far_proj=float(Lwr[b].sum() / Lrr), n_near_classes=int(len(a)), near_pairs=int(sz[a].sum()), far_pairs=int(sz[b].sum()))
res['split_by_threshold'] = {f'dmin2<={t}': grp(dm <= t) for t in (0, 1, 2, 4)}
# per class
rows = []
for c in range(NCL):
    q = iw[c]; rows.append(dict(cls=c, rep_bonds=info[c]['rep'], types=info[c]['types'], size=info[c]['size'], dmin2=info[c]['dmin2'], share_sites=info[c]['share'],
        norm2_share=float(Lww[c, c] / Lrr), proj_share=float(Lwr[c] / Lrr), w_norm2=float(G[q, q] / Grr), w_tangent_share=float(1 - Lww[c, c] / G[q, q]) if G[q, q] > 0 else None))
res['classes'] = rows
# per bond-type combination and dmin2 (groups)
groups = {}
for c in range(NCL): groups.setdefault((tp[c], dm[c]), []).append(c)
res['by_type_dmin2'] = [dict(types=list(k[0]), dmin2=int(k[1]), n_classes=len(v), norm2_share=float(Lww[np.ix_(v, v)].sum() / Lrr), proj_share=float(Lwr[v].sum() / Lrr)) for k, v in sorted(groups.items())]
# broken: wrong-sign exchange in the classes (a) sign per executed swap (wB), (b) all doubles flipped
LB = Lg(list(iwB), list(iwB)); LBr = Lg(list(iwB), [rr])[:, 0]; LSr = Lg(sing, [rr])[:, 0]; LSB = Lg(sing, list(iwB)).sum(0)
res['broken_swapsign_share_of_lost'] = float((LBr.sum() + LSr.sum()) / Lrr)
vv = LB.sum() + Lg(sing, sing).sum() + 2 * LSB.sum(); res['broken_swapsign_norm2_ratio'] = float(vv / Lrr)
res['broken_flipall_share_of_lost'] = float((-Lwr.sum() + LSr.sum()) / Lrr)
json.dump(res, open(f'{RUN}/et6e_results' + os.environ.get('ET6E_TAG', '') + '.json', 'w'), indent=1)
print('tangent share', res['tangent_share_second_step']); print('containment: all pieces share of lost', res['all_pieces_share_of_lost'], 'err', res['containment_error'])
print('singles+diag lost share', res['singles_diag_lost_share'], res['singles_diag_inside_tangent_check'])
for k, v in res['split_by_threshold'].items(): print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in v.items()})
print('broken swap-sign share', res['broken_swapsign_share_of_lost'], 'norm2 ratio', res['broken_swapsign_norm2_ratio'], ' flip-all', res['broken_flipall_share_of_lost'])
