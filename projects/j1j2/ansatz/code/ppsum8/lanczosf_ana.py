"""lanczosf_ana.py OUTJSON FILE1.npz [FILE2.npz ...]: Lanczos-guide factor f (theory item 64c), from the per-row e_A of lanczosf_eA.py.
  f = <[(1-a) + alpha(e_K - a e_A - E(1-a))]^2>_K / ((1-w) <[1 + alpha(e_K - E)]^2>_K),   a = PK/K, (1-w) = <(1-a)^2>_K
  R = (1-P)K = (1-a)K:  <L^2>_R = N/<(1-a)^2> = (1 + alpha Delta_R)^2 + alpha^2 sigma_R^2,  E_R = <(1-a)(e_K - a e_A)>/<(1-a)^2> (= <R|H|R>/<R|R>),
  sigma_R^2 = <(e_K - a e_A)^2>/<(1-a)^2> - E_R^2,  Delta_R = E_R - E.   [(H R)/K = e_K - a e_A, H real symmetric]
Errors: bootstrap over chains (rows carry the chain index).  1-w denominator: (i) <(1-a)^2> on the SAME rows, (ii) 2.1181e-3 from all 64000 rows (kA1_64k.json).
alpha, E from /scratch/a/A.Otaifi/j1j2_runs/r8x8_Kbase/inputs/consts.json."""
import sys, json
import numpy as np
C = json.load(open('/scratch/a/A.Otaifi/j1j2_runs/r8x8_Kbase/inputs/consts.json')); AL = C['alpha']; E0 = C['E']
Z = [np.load(f) for f in sys.argv[2:]]
cat = lambda k: np.concatenate([z[k] for z in Z])
a = cat('a').real; eA = cat('eA').real; aeA = cat('aeA').real; eK = cat('ELK').real; ch = cat('chain'); r = cat('r')
ONEW = 1 - json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_8x8_fitK/kA1_64k.json'))['w_A1']
rng = np.random.default_rng(3)
u = np.unique(ch); grp = [np.where(ch == q)[0] for q in u]


def stats(s, al=AL, E=E0, eAmode='true', onew=None):
    A, EK = a[s], eK[s]; EA_ = aeA[s] if eAmode == 'true' else A * EK
    ow = np.mean((1 - A) ** 2) if onew is None else onew
    N = np.mean(((1 - A) + al * (EK - EA_ - E * (1 - A))) ** 2); D = np.mean((1 + al * (EK - E)) ** 2)
    ER = np.mean((1 - A) * (EK - EA_)) / np.mean((1 - A) ** 2)
    s2 = np.mean((EK - EA_) ** 2) / np.mean((1 - A) ** 2) - ER ** 2
    return dict(f=N / (ow * D), ow=ow, LR2=N / np.mean((1 - A) ** 2), LK2=D, ER=ER, Delta=ER - E, sig2=s2,
                p1=(1 + al * (ER - E)) ** 2, p2=al ** 2 * s2, w=np.mean(A), w2=np.mean(A * A),
                EA_rew=np.mean(A * EK) / np.mean(A), EA_dir=np.mean(A * EA_) / np.mean(A * A), EKm=np.mean(EK))


def boot(fn, nb=400):
    v = np.array([fn(np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(nb)])
    return float(v.std())


allr = np.arange(len(a)); o = {'n_rows': len(a), 'n_chains': len(u), 'alpha': AL, 'E': E0, 'files': sys.argv[2:]}
base = stats(allr); o['main_same_rows'] = {k: float(v) for k, v in base.items()}
for k in ('f', 'ow', 'LR2', 'ER', 'Delta', 'sig2', 'p1', 'p2', 'w', 'EA_rew', 'EA_dir', 'EKm'):
    o['main_same_rows'][k + '_err'] = boot(lambda s, k=k: stats(s)[k])
fb = stats(allr, onew=ONEW); o['f_fixed_onew'] = float(fb['f']); o['f_fixed_onew_err'] = boot(lambda s: stats(s, onew=ONEW)['f'])
o['EA_dir_minus_rew'] = float(base['EA_dir'] - base['EA_rew']); o['EA_dir_minus_rew_err'] = boot(lambda s: stats(s)['EA_dir'] - stats(s)['EA_rew'])
o['identity_LR2'] = float(base['LR2'] - (base['p1'] + base['p2']))
# known cases
o['known_alpha0_f'] = float(stats(allr, al=0.0)['f'])
o['known_alpha_flipped_f'] = float(stats(allr, al=-AL)['f']); o['known_alpha_flipped_err'] = boot(lambda s: stats(s, al=-AL)['f'])
o['broken_eA_eq_eK_f'] = float(stats(allr, eAmode='eK')['f']); o['broken_eA_eq_eK_err'] = boot(lambda s: stats(s, eAmode='eK')['f'])
o['known_1mw_subset_<(1-a)^2>'] = float(base['ow']); o['known_<a>_stored_r'] = float(r.mean()); o['known_<a>_recomp'] = float(a.mean())
o['ow_recorded'] = ONEW
json.dump(o, open(sys.argv[1], 'w'), indent=1); print(json.dumps(o, indent=1))
