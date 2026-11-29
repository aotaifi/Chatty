"""grade_n.py: Test N grading, sign s1. usage: python3 grade_n.py /scratch/a/A.Otaifi/ansatz_runs/pfaffian_n
Best (sigma, seed) at M=128 per target (direct eps2); exact E_FN[s1] of base x exp(s * sum c h); s in 0,.5,1,1.5,2 then refined to 0.1."""
import os, sys, json, glob, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS, delta0 as D0M
R = sys.argv[1]; T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
Z = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z'
CR = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n)
s1 = np.load(f'{Z}/s1.npy').astype(np.float64)
lA = np.load(CR).astype(np.float64); lA1 = lA + 3.9 * np.load(f'{Z}/fJ.npy')
BASE = [lA, lA1, lA]; EB = [2.5034e-5, 1.0185e-5, 2.5034e-5]; ET = [1.6077e-5, 7.978e-6, 7.978e-6]
res = {}
banks = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in sorted(glob.glob(f'{R}/s*_b*/gram_result.json'))}
K, Vm, D0 = BS.build(n, s1); log('built')
for ti in range(3):
    cand = {k: v[f'T{ti + 1}'].get('M128_direct', np.inf) for k, v in banks.items()}; best = min(cand, key=cand.get)
    combo = np.load(f'{R}/{best}/combo128.npy')[ti]; cache = {}
    def solve(s):
        s = round(float(s), 4)
        if s in cache: return
        r, _ = D0M.efn_vec(K, Vm, D0, n, BASE[ti] + s * combo); cache[s] = r['dE_site']; log(f'T{ti + 1} {best} s={s}: dE/site {r["dE_site"]:.5e} it {r["iters"]} res {r["res"]:.1e}')
    for s in (0, 0.5, 1, 1.5, 2): solve(s)
    for _ in range(12):
        b = min(cache, key=cache.get); new = [round(x, 4) for x in (b - 0.1, b + 0.1) if x >= -1e-9 and round(x, 4) not in cache]
        # first bracket with the coarse grid: step to 0.1 only around the minimum
        if not new: break
        for x in new: solve(x)
    b = min(cache, key=cache.get)
    res[f'T{ti + 1}'] = dict(best_bank=best, eps2_128_direct=cand[best], scan=cache, s_best=b, E_FN_min=cache[b], E_base=EB[ti], E_target=ET[ti],
                             E_base_this_run=cache[0.0], tax_over_gain=(cache[b] - ET[ti]) / (EB[ti] - ET[ti]), tax_over_gain_s0check=(cache[0.0] - ET[ti]) / (EB[ti] - ET[ti]))
    json.dump(res, open(f'{R}/grade_result.json', 'w'), indent=1, default=float)
log('DONE')
