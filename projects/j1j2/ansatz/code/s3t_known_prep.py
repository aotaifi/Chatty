"""s3t_known_prep.py OUTDIR: small inputs of the T1 known case bc, made on the workstation (no GPU): walkers100.npy = last block-end walkers of grade/P0/P0_0 (first 100 rows);
c_rows.npz = 2000 random rows of the round-1 copy fit's pool (fit_r1/inputs lr, sg, words at sub450k idx order) with the fit's own d_all (fit_r1/out/d_all.npy)."""
import sys, numpy as np
o = sys.argv[1]; R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'
W = np.load(f'{R}/grade/P0/P0_0/walkers.npy', mmap_mode='r'); np.save(f'{o}/walkers100.npy', np.asarray(W[-1][:100]).astype(np.int8))
IDX = np.sort(np.load(f'{R}/inputs/sub450k.npz')['idx']); dall = np.load(f'{R}/fit_r1/out/d_all.npy'); assert len(IDX) == len(dall)
rows = np.sort(np.random.default_rng(11).choice(len(IDX), 2000, replace=False)); gi = IDX[rows]
I = f'{R}/fit_r1/inputs'
np.savez(f'{o}/c_rows.npz', lr=np.load(f'{I}/lr.npy', mmap_mode='r')[gi], sg=np.load(f'{I}/sg.npy', mmap_mode='r')[gi], words=np.load(f'{I}/words.npy', mmap_mode='r')[gi], d_all=dall[rows], rows=rows)
print('prep done', np.load(f'{o}/c_rows.npz')['lr'].shape)
