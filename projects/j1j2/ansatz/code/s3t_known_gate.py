"""s3t_known_gate.py KNOWN_DIR [--tol 1e-9]: verdict of the T1 grade known cases (s3t_known.sbatch).
 a    : grade/T1/known/a/E_mix_all (kind T, no thetas, alpha 0, chain 0, 10 blocks) vs grade/P0/P0_0/E_mix_all[:10] per site: PASS if max |diff| <= tol.
 a_x1 : kind T, no thetas, stock consts vs grade/X1_a40/X1_0/E_mix_all[:10]: informative (shows T at stock consts is X1); and a vs a_x1 must DIFFER (the alpha = 0 consts act).
 bc   : known/bc/known_bc.json pass flag.
Prints KNOWN_T1 PASS|FAIL line; also s per block (median of blocks 2..10 of a)."""
import sys, os, json
import numpy as np
D = sys.argv[1]; tol = float(sys.argv[sys.argv.index('--tol') + 1]) if '--tol' in sys.argv else 1e-9
G = os.path.dirname(os.path.dirname(os.path.abspath(D))) if os.path.basename(os.path.abspath(D)) == 'known' else D
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/grade'
ea = np.load(f'{D}/a/E_mix_all.npy'); ex = np.load(f'{D}/a_x1/E_mix_all.npy'); p0 = np.load(f'{R}/P0/P0_0/E_mix_all.npy')[:10]; x1 = np.load(f'{R}/X1_a40/X1_0/E_mix_all.npy')[:10]
assert ea.shape == (10,) and ex.shape == (10,)
da = float(np.max(np.abs(ea - p0))); dx = float(np.max(np.abs(ex - x1))); dax = float(np.max(np.abs(ea - ex)))
sec = [json.loads(l)['sec'] for l in open(f'{D}/a/blocks.jsonl')]; spb = float(np.median(sec[1:]))
sec_x = [json.loads(l)['sec'] for l in open(f'{D}/a_x1/blocks.jsonl')]
bc = json.load(open(f'{D}/bc/known_bc.json'))
print(f'a: T(alpha 0, no theta) vs P0_0 first 10 blocks: max|dE|/site {da:.3e} (per block {np.array2string(np.abs(ea - p0), precision=2)})')
print(f'a_x1: T(stock consts, no theta) vs X1_a40/X1_0 first 10 blocks: max|dE|/site {dx:.3e}; a vs a_x1 max {dax:.3e} (must be > tol, else alpha 0 consts did not act)')
print(f'b: {json.dumps(bc["b"])}'); print(f'c: {json.dumps(bc["c"])}')
print(f's/block (median blocks 2-10) T alpha0 {spb:.2f}; T stock {float(np.median(sec_x[1:])):.2f}; first block {sec[0]:.1f} s')
ok = da <= tol and dax > tol and bc['pass']
print('KNOWN_T1', 'PASS' if ok else 'FAIL', f'a {da <= tol} (max diff {da:.3e}, tol {tol:g}) a_vs_x1_differ {dax > tol} bc {bc["pass"]}')
sys.exit(0 if ok else 1)
