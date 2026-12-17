"""anat_six_exact.py OUTJSON: EXACT tangent share of the variational step at the 6x6 fully projected pair product (rpT1_pp_17163493), from the stored exact moments:
Cov(O, E_L) = <O H psi> - <O> E (moments hvmom, extra vector H psi), S = centred covariance of the 1296 raw f-derivatives (S_g.npz / moments), var(E_L) = <(H psi)^2> - E^2 (exact sums over the T x flip representatives with weights n).
share(eps) = c^T (S + eps mu)^-1 c / var(E_L), c = Cov(O, E_L); eps relative to the largest eigenvalue of S (as fs_solve); also the pseudo-inverse share with eigenvalue cut."""
import sys, os, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'fngrad'))
import fs_lib as F
OUT = '/scratch/a/A.Otaifi/fnslope_pp_data'; MOM = OUT + '/hvmom'; d = '/scratch/a/A.Otaifi/symK_6x6_data/'
files = sorted([q for q in glob.glob(f'{MOM}/moments_*_*.npz') if 'ckpt' not in q], key=lambda p: int(os.path.basename(p).split('_')[1]))
mom = F.Moments(1296, 9, 630, 1)
for p in files:
    z = np.load(p)
    for k in F.Moments.FIELDS:
        if k != 'next': setattr(mom, k, getattr(mom, k) + (z[k] if z[k].ndim else float(z[k])))
nr = mom.nrm; O, S_ = F.centred(mom); hv = np.load(f'{OUT}/hv.npz'); Eb = float(hv['Ebar']); n = np.load(d + 'n.npy').astype(np.float64); Hp = hv['gm0']
varEL = float(np.sum(n * Hp * Hp) - Eb ** 2); c = mom.gx[:, 0] / nr - O * Eb
ev, V = np.linalg.eigh(S_); ev = np.maximum(ev, 0); mu = ev[-1]; cv = V.T @ c; res = dict(files=[os.path.basename(p) for p in files], nrm=nr, wtot=mom.wtot, varEL_total_units=varEL, Ebar=Eb, share={})
for eps in (1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12): res['share'][f'{eps:g}'] = float(np.sum(cv ** 2 / (ev + eps * mu)) / varEL)
for cut in (1e-8, 1e-10, 1e-12):
    k = ev > cut * mu; res['share'][f'pinv_cut_{cut:g}'] = float(np.sum(cv[k] ** 2 / ev[k]) / varEL); res.setdefault('rank', {})[f'{cut:g}'] = int(k.sum())
res['n_eig_above_1e-6'] = int((ev > 1e-6 * mu).sum()); res['E_per_site_above_E0'] = None
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
