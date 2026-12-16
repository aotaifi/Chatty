"""fs_vsolve.py OUT MOMDIR RUNDIR: variational direction for the pair product.  Merges the moments of the pass with the extra vector H psi (FS_GX = OUT/hv.npz, FS_MOM = MOMDIR):
 g_F = <G O> (centred), g_V = 2 Cov(O, E_L) = 2 (sum n (H psi) dpsi - <O> Ebar), S.
 For ridge eps in 1e-5, 1e-6:  d_F = (S+eps mu)^-1 g_F, d_V = (S+eps mu)^-1 g_V, c = d_F.S.d_V / d_V.S.d_V, r = d_F - c d_V (S metric as in the brief).
 Writes OUT/dirs_r.npz (d_<eps> = -r, descent direction, t = 1 the full step of d_F's size), RUNDIR/solve_r.json (Gamma = g_F.r = first-order slope per unit t, same layout as solve.json), RUNDIR/vsolve.json."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F
OUT, MOM, RUNDIR = sys.argv[1:4]; L = int(os.environ.get('FS_L', '6')); NP = L ** 4; JJ = F.Jast(L)
files = sorted([q for q in glob.glob(f'{MOM}/moments_*_*.npz') if 'ckpt' not in q], key=lambda p: int(os.path.basename(p).split('_')[1]))
mom = F.Moments(NP, JJ.ncls, JJ.npair, 1)
for p in files:
    z = np.load(p)
    for k in F.Moments.FIELDS:
        if k != 'next': setattr(mom, k, getattr(mom, k) + (z[k] if z[k].ndim else float(z[k])))
spans = [tuple(int(x) for x in os.path.basename(p)[len('moments_'):-4].split('_')) for p in files]
assert spans[0][0] == 0 and all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)), spans
from math import comb
assert abs(mom.wtot - comb(L * L, L * L // 2)) < 0.5
nr = mom.nrm; O, S_ = F.centred(mom); Gbar = mom.Gm / nr; gF = mom.g / nr - Gbar * O; Eb = float(np.load(f'{OUT}/hv.npz')['Ebar'])
gV = 2 * (mom.gx[:, 0] / nr - O * Eb)
old = np.load(f'{OUT}/S_g.npz'); res = dict(ranges=spans, S_vs_stored_maxrel=float(np.abs(S_ - old['S']).max() / np.abs(old['S']).max()), gF_vs_stored_maxrel=float(np.abs(gF - old['g']).max() / np.abs(old['g']).max()),
                                             norm_gV=float(np.linalg.norm(gV)), norm_gF=float(np.linalg.norm(gF)))
dirs = {}; sol = dict(ridge={})
for eps in (1e-5, 1e-6):
    xF, mu, _ = F.ridge_solve(S_, gF, eps); xV, _, _ = F.ridge_solve(S_, gV, eps)
    aFF = xF @ S_ @ xF; aVV = xV @ S_ @ xV; aFV = xF @ S_ @ xV; c = aFV / aVV; r = xF - c * xV
    cosS = aFV / np.sqrt(aFF * aVV); cosR = (gF @ xV) / np.sqrt((gF @ xF) * (gV @ xV))
    rSr = r @ S_ @ r; Gr = float(gF @ r); flip = 1.0
    if Gr < 0: flip = -1.0; Gr = -Gr; r = -r   # S-metric projection with a ridge can leave g_F.r < 0: then the descent direction is +r
    res[f'{eps:g}'] = dict(cos_S_dF_dV=float(cosS), cos_ridge_metric=float(cosR), share_left_1m_cos2=float(1 - cosS ** 2), coeff_c=float(c), Gamma_dF=float(gF @ xF), Gamma_r=Gr, r_S_norm=float(np.sqrt(rSr)),
                           first_order_gain_ratio_r_over_dF=float(Gr / (gF @ xF)), gV_dot_dV=float(gV @ xV), gV_dot_r=float(gV @ r), r_flipped_to_descend=bool(flip < 0))
    dirs[f'd_{eps:g}'] = -r; sol['ridge'][f'{eps:g}'] = dict(Gamma=Gr)
np.savez(f'{OUT}/dirs_r.npz', **dirs); json.dump(sol, open(f'{RUNDIR}/solve_r.json', 'w'), indent=1); json.dump(res, open(f'{RUNDIR}/vsolve.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
