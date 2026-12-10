"""termvals.py OUT: per-term values D_t (1024-image sums) of the stored fits fit_T1.npz and fit_T3.npz on K's rows: all held-out rows, and the
train rows each fit used (fit8.fit: seed 400 + T, Ns = 60000 T; T = 3: a random 30000 of them).  -> OUT npz (FN-lead check 2026-12-10)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum8lib as S
from fit8 import Data
RUN = '/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_8x8_fitK'
out = sys.argv[1]; D = Data(); T0 = time.time(); res = dict(held=D.held)
for T in (1, 3):
    z = np.load(f'{RUN}/fit_T{T}.npz'); fs = z['fs']
    tr = np.sort(np.random.default_rng(400 + T).choice(D.train, min(60000 * T, len(D.train)), replace=False))
    if T == 3: tr = np.sort(np.random.default_rng(7).choice(tr, 30000, replace=False))
    res[f'train_T{T}'] = tr
    res[f'Dtr_T{T}'] = S.values(fs, D.words[tr]); print(f'{time.time() - T0:.0f}s PROGRESS T{T} train', flush=True)
    res[f'Dho_T{T}'] = S.values(fs, D.words[D.held]); print(f'{time.time() - T0:.0f}s PROGRESS T{T} held', flush=True)
    res[f'c_T{T}'] = z['c']
np.savez(out, **res); print('TERMVALS DONE', flush=True)
