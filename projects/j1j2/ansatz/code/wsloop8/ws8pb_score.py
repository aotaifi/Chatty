"""ws8pb_score.py DAT OUT: held-out shares of the propagator-backflow curvature columns on the same lost vector (ws8bf_score conventions: joint projection of [O, Jastrow], greedy b^2/K, ridge, held-out R2,
walker-bootstrap error), with the bond copies at 16 and 64 as reference on the same vector."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
from ws8r2 import groups
from ws8ep_iv import orth
import ws8bf_score as T
log = W.log


def main():
    DAT, OUT = sys.argv[1], sys.argv[2]
    q = np.load(f'{DAT}/base.npz'); P_, H, O, Zb, Fj, gid = q['P'], q['H'], q['O'], q['Zb'], q['Fj'], q['gid']; el = H / P_; n = len(P_)
    C2 = np.load(f'{DAT}/pb_c2.npy'); lab = list(np.load(f'{DAT}/pb_meta.npz')['labels']); res = dict(labels=lab, n_cols=int(C2.shape[1]))
    O2 = np.concatenate([O, Fj], 1)
    for tag in ('A', 'B', 'C'):
        if tag == 'A': tr, he = groups(gid)
        else:
            m = {'B': (0, 3), 'C': (8, 11)}[tag]; he = np.where((gid % 20 >= m[0]) & (gid % 20 < m[1]))[0]; tr = np.setdiff1d(np.arange(n), he)
        prs, yc = T.ridge_pred(O2, el, tr, [1e-6, 1e-4, 1e-2, 1e-1]); lam = max(prs, key=lambda l: T.r2(yc, prs[l], he)); y = yc - prs[lam]
        Zo = orth(C2, O2, tr); Zb_o = orth(Zb, O2, tr); r = dict(ridge_primary=lam, n_train=int(len(tr)), n_held=int(len(he)))
        r['single'] = {lab[j]: T.score(Zo[:, [j]], y, tr, he, gid, err=(tag == 'A' and j < 4)) for j in range(Zo.shape[1])}
        r['plain4_together'] = T.score(Zo[:, :4], y, tr, he, gid)
        order, out = T.run_family(f'{tag}/prop greedy', Zo, y, tr, he, gid, [1, 2, 4, 8, 16, 32, Zo.shape[1]], err=True)
        r['greedy'] = dict(order=[int(o) for o in order], held={k: v for k, v in out.items()}, picked=[lab[o] for o in order[:16]])
        env = Zo[:, 4:]; oe, oute = T.run_family(f'{tag}/env-only greedy', env, y, tr, he, gid, [1, 2, 4, 8, 16, 32, env.shape[1]], err=True); r['greedy_env_only'] = dict(order=[int(o) for o in oe], held=oute)
        ob, outb = T.run_family(f'{tag}/bond copies', Zb_o, y, tr, he, gid, [16, 64], err=True); r['bond_copies'] = dict(held=outb)
        rng = np.random.default_rng(5); yp = rng.permutation(y); op, outp = T.run_family(f'{tag}/permuted target', Zo, yp, tr, he, gid, [4, 16, Zo.shape[1]], err=False); r['broken_permuted'] = {k: v['held_best'] for k, v in outp.items()}
        res[f'split_{tag}'] = r; json.dump(res, open(f'{OUT}/pb_score.json', 'w'), indent=1, default=float)
    log('PB SCORE DONE')


if __name__ == '__main__': main()
