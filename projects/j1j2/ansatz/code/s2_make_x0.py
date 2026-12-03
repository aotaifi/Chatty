"""s2_make_x0.py OUTDIR: initial walkers of the 8 chain PAIRS of the round-2 gate: X0_pair_k.npy (k = 0..7), 256 configurations each, Born bulk rows (src == 1: beta = 1 draws of |B_0|^2, decades >= -1) of the stage-1 pool,
drawn WITHOUT replacement, disjoint across the 8 starts and from every start file of stage 1 (ts/inputs/X0_*.npy) and of the round-1 staging (r8x8_exp1_r1/inputs/X0_*.npy).  Both arms of pair k read the SAME file."""
import sys, os, glob, json, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import s1_8x8_lib as S1L
T = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'; OUT = sys.argv[1]
src = np.load(f'{T}/src.npy'); words = np.load(f'{T}/words.npy', mmap_mode='r'); ids = np.nonzero(src == 1)[0]; rng = np.random.default_rng(20261204)
used = set()
for f in glob.glob('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/ts/inputs/X0_*.npy') + glob.glob('/scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1/inputs/X0_*.npy') + glob.glob('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/x0/*.npy'):
    X = np.load(f).astype(np.int64); 
    if X.ndim == 2 and X.shape[1] == 64: used.update(((X > 0).astype(np.uint64) << np.arange(64, dtype=np.uint64)[None]).sum(1).astype(np.uint64).tolist())
w_all = np.asarray(words[ids]); ok = np.array([int(w) not in used for w in w_all]); ids = ids[ok]; print('excluded', int((~ok).sum()), 'previous-start words; candidates', len(ids))
sel = rng.choice(ids, 8 * 256, replace=False); info = {}
for k in range(8):
    X = S1L.unpack_words(np.asarray(words[np.sort(sel[k * 256:(k + 1) * 256])])).astype(np.int8); assert X.shape == (256, 64) and (X.sum(1) == 0).all()
    np.save(f'{OUT}/X0_pair_{k}.npy', X); info[f'pair_{k}'] = hashlib.sha256(X.tobytes()).hexdigest()[:16]
info['distinct_total'] = int(len(np.unique(np.asarray(words[np.sort(sel)])))); info['n_previous_words_excluded'] = len(used); json.dump(info, open(f'{OUT}/x0_info.json', 'w'), indent=1); print(info)
