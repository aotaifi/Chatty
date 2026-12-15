"""fs_solve.py OUT RUNDIR: merge the range moments of fs_pass.py, then for ridges 1e-4, 1e-5 (primary), 1e-6 (relative to the largest eigenvalue of S, as fg_solve.py):
 natural-gradient direction d = -(S + eps mu)^-1 g (t = 1 is the full step; first-order slope -Gamma), Gamma/<G^2>, growth scores of the symmetric two-body Jastrow (9 classes) and of
 the plain all-pairs Jastrow (630), made orthogonal to the pair-product tangent.  Writes RUNDIR/solve.json and OUT/dirs.npz."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F
OUT, RUNDIR = sys.argv[1:3]; L = int(os.environ.get('FS_L', '6')); NPAR = L ** 4; JJ = F.Jast(L)
files = sorted([q for q in glob.glob(f'{OUT}/moments_*_*.npz') if 'ckpt' not in q], key=lambda p: int(os.path.basename(p).split('_')[1]))
mom = F.Moments(NPAR, JJ.ncls, JJ.npair, len(np.load(f'{OUT}/lazy.npz')['ms'])); cover = []
for p in files:
    z = np.load(p)
    for k in F.Moments.FIELDS:
        if k != 'next': setattr(mom, k, getattr(mom, k) + (z[k] if z[k].ndim else float(z[k])))
    cover.append((os.path.basename(p), int(z['next'])))
spans = [tuple(int(x) for x in os.path.basename(p)[len('moments_'):-4].split('_')) for p in files]
assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)), spans
assert all(c[1] == s[1] for c, s in zip(cover, spans)), (cover, spans)
assert spans[0][0] == 0
from math import comb
assert abs(mom.wtot - comb(L * L, L * L // 2)) < 0.5, ('coverage: sum of weights', mom.wtot)
res = dict(ranges=spans, norm=mom.nrm, g_dot_psi=mom.Gm, G2=mom.G2)
nr = mom.nrm; O, S_ = F.centred(mom); Gbar = mom.Gm / nr; g = mom.g / nr - Gbar * O; G2c = mom.G2 / nr - Gbar ** 2
ev = np.linalg.eigvalsh(S_); res.update(S_eig_max=float(ev[-1]), S_eig_min=float(ev[0]), n_eig_above=dict((f'{e:g}', int(np.sum(ev > e * ev[-1]))) for e in (1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4)), G2_centred=float(G2c), norm_g=float(np.linalg.norm(g)))
dirs = {}; res['ridge'] = {}
for eps in (1e-4, 1e-5, 1e-6):
    x, mu, _ = F.ridge_solve(S_, g, eps); d = -x; Gam = float(g @ x)
    r = dict(Gamma=Gam, q_g=Gam / G2c, slope_per_unit_t=-Gam, d_S_norm=float(np.sqrt(d @ S_ @ d)), d_norm=float(np.linalg.norm(d)), score_sym=F.scores(mom, eps, 'sym'), score_plain=F.scores(mom, eps, 'plain'))
    res['ridge'][f'{eps:g}'] = r; dirs[f'd_{eps:g}'] = d
# score vs the ridge of the orthogonalisation (sensitivity)
res['score_vs_ridge'] = {f'{e:g}': dict(sym=F.scores(mom, e, 'sym')['score'], plain=F.scores(mom, e, 'plain')['score'], q_in_form=F.scores(mom, e, 'sym')['q_in_form']) for e in (1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3)}
ks = list(dirs); res['cos_between_d_Smetric'] = {f'{a}|{b}': float(dirs[a] @ S_ @ dirs[b] / np.sqrt((dirs[a] @ S_ @ dirs[a]) * (dirs[b] @ S_ @ dirs[b]))) for i, a in enumerate(ks) for b in ks[i + 1:]}
LZ = [int(x) for x in np.load(f'{OUT}/lazy.npz')['ms']]; GX = mom.gx / nr; res['lazy'] = {}
for eps in (1e-4, 1e-5, 1e-6):
    Si = lambda v, e=eps: F.ridge_solve(S_, v, e)[0]; sg_ = Si(g); gg = float(g @ sg_); row = {}
    for j, m in enumerate(LZ):
        gt = GX[:, j]; sgt = Si(gt); gtgt = float(gt @ sgt); row[str(m)] = dict(cos_S=float(gt @ sg_ / np.sqrt(gtgt * gg)), length_ratio=float(np.sqrt(gtgt / gg)), Gamma_lazy=gtgt)
    res['lazy'][f'{eps:g}'] = row
print(json.dumps(res['lazy']))
np.savez(f'{OUT}/dirs.npz', **dirs); np.savez(f'{OUT}/S_g.npz', S=S_, g=g, O=O)
json.dump(res, open(f'{RUNDIR}/solve.json', 'w'), indent=1, default=float); print(json.dumps({k: res[k] for k in ('S_eig_max', 'n_eig_above', 'G2_centred', 'norm_g', 'g_dot_psi')}, default=float)); print(json.dumps(res['ridge'], default=float)[:3000]); print(json.dumps(res['score_vs_ridge']))
