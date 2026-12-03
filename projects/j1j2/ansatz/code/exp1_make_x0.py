"""exp1_make_x0.py OUTDIR: initial walkers for the experiment-1 grades: 16 starts X0_{ARM}_{k}.npy (ARM in P0, E1, C0, K; k = 0..3), 256 configurations each, drawn WITHOUT replacement and disjoint across all 16 from the Born bulk rows (src == 1: beta = 1 draws of |B_0|^2, decades >= -1) of the S1 pool;
|B_0|^2 differs from |S|^2 by 14% in ln-rho rms (exp1_ess_reweight.py), so these are near-Born starts; burn 20 blocks."""
import sys, os, json, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import s1_8x8_lib as S1L
T = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'; OUT = sys.argv[1]
src = np.load(f'{T}/src.npy'); words = np.load(f'{T}/words.npy', mmap_mode='r'); ids = np.nonzero(src == 1)[0]; rng = np.random.default_rng(20261203)
sel = rng.choice(ids, 16 * 256, replace=False); info = {}
for a, arm in enumerate(('P0', 'E1', 'C0', 'K')):
    for k in range(4):
        i = (a * 4 + k) * 256; X = S1L.unpack_words(np.asarray(words[np.sort(sel[i:i + 256])])).astype(np.int8); assert X.shape == (256, 64) and (X.sum(1) == 0).all()
        np.save(f'{OUT}/X0_{arm}_{k}.npy', X); info[f'{arm}_{k}'] = hashlib.sha256(X.tobytes()).hexdigest()[:16]
allw = np.asarray(words[np.sort(sel)]); assert len(np.unique(allw)) == 16 * 256; info['distinct_total'] = int(len(np.unique(allw)))
json.dump(info, open(f'{OUT}/x0_info.json', 'w'), indent=1); print(info)
