"""ws8sdgref.py TERMDIR SEEDS_NPZ WALKERS NROWS: CPU reference for ws8_sdgtest.py: X = rows of block 100 of WALKERS, a = TERMDIR/a.npy, cpu = psi(y_b)/psi(x) (numba seeded value kernel) in np.nonzero(anti) order -> TERMDIR/ref.npz."""
import sys, os
import numpy as np
import ws8sdlib as SD, ppsum8lib as S
d, sdp, wk, B = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); X = np.load(wk, mmap_mode='r')[100][:B].astype(np.int8); a = np.load(f'{d}/a.npy'); f = np.load(f'{d}/t00.npz')['f']; sd = SD.Seeds.from_npz(sdp)
anti = X[:, S.BI] != X[:, S.BJ]; wi, bi = np.nonzero(anti); Y = X[wi].copy(); q = np.arange(len(wi)); Y[q, S.BI[bi]], Y[q, S.BJ[bi]] = X[wi, S.BJ[bi]], X[wi, S.BI[bi]]
px = SD.evaluate(f, sd, a, S.pack(np.where(X > 0, 1, -1)))[0]; py = SD.evaluate(f, sd, a, S.pack(np.where(Y > 0, 1, -1)))[0]; np.savez(f'{d}/ref.npz', X=X, cpu=py / px[wi]); print('ref written', len(wi))
