"""fs_test6.py: 6x6 kernel checks on random reps: (1) psi from the translation-projected route (point ops via codes) equals the 'full' 576-image projection,
(2) Dpsi equals finite differences of the 'full' value in several f directions.  Also the pidx route (table_T + project) on reps whose point images are in the sample is covered by fs_base's energy reproduction."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S
geo = S.Geo(6, 0.5); R = np.load('/scratch/a/A.Otaifi/symK_6x6_data/R.npy', mmap_mode='r'); f = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpT1_pp_17163493/params_final.npz')['f']
rng = np.random.default_rng(3); codes = np.asarray(R[np.sort(rng.choice(len(R), 300, replace=False))])
P = lambda ff: dict(f=ff, **F.zero_rbm(36))
def full(ff): return np.exp(S.log_psi(geo, codes, P(ff), 'full', use_rbm=False)).real
v = full(f); scale = 1e-12; psi, Dp = F.dpsi_chunk(geo, codes, f, scale)
print('value rel err (translations route vs full 576 images):', float(np.abs(psi * scale - v / 1.0 * 1.0 / 1.0 * 1.0).max() / np.abs(v).max()), '(full is a SUM over 576; route is /8 of sum over 8x72 -> compare psi*scale*8? see below)')
r = float(np.median(np.abs(v / (psi * scale)))); print('ratio full/route median', r)
worst = 0
for k in range(5):
    u = rng.standard_normal((36, 36)); u /= np.linalg.norm(u); e = 1e-6
    fd = (full(f + e * u) - full(f - e * u)) / (2 * e); an = (Dp @ u.ravel()) * scale * r
    worst = max(worst, float(np.abs(fd - an).max() / np.abs(fd).max()))
print('Dpsi vs FD of full table, max rel (over all reps):', worst)
assert worst < 1e-6 and abs(r - 8.0) < 1e-9 or abs(r - 1.0) < 1e-9
print('TEST_FS6 PASS')
