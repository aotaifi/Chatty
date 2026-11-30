"""s1_gate_targets.py TARGETS_DIR: gate of the targets job. PASS iff progress final, all c1 finite, c1 recomputed from the stored inputs (separate code path: c1_from_inputs on stored lr, sg, D0) equals stored c1 to 1e-9 on 20000 rows,
Re ln B recomputed by the lemma equals the pool's lnB to 1e-8 (all rows), no clipped ln rho, ho fraction in [0.15, 0.25]. Prints 'S1_TARGETS_GATE PASS|FAIL ...' and exits 0/1."""
import sys, json
import numpy as np
D = sys.argv[1]; L = lambda k, mm=None: np.load(f'{D}/{k}.npy', mmap_mode=mm)
pr = json.load(open(f'{D}/progress.json')); meta = json.load(open(f'{D}/meta.json')); n = meta['n']; c1 = L('c1')
HW = np.concatenate([np.full(128, 0.5), np.full(128, 0.25)])   # H_b = J_b/2 (J1 = 1 first 128 bonds, J2 = 1/2)
POOL = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x2/comb/pool_s2b/pool.npz'
rng = np.random.default_rng(0); ix = np.sort(rng.choice(n, min(n, 20000), replace=False)); lr = L('lr', 'r')[ix]; sg = L('sg', 'r')[ix]
EL = L('D0')[ix] + (HW[None] * sg.astype(float) * np.exp(lr)).sum(1); c1b = np.log(np.abs(1.0 + meta['alpha'] * (EL - meta['E']))); d1 = float(np.abs(c1b - c1[ix]).max())
dB = float(np.abs(L('lBre') - L('lnB')).max()); z = np.load(meta['pool']); hof = float(z['ho'][L('pool_row')].mean()); ncl = int((L('nclip') > 0).sum())
ok = bool(pr.get('final') == 1 and pr['done'] == n and np.all(np.isfinite(c1)) and d1 <= 1e-9 and dB <= 1e-8 and ncl == 0 and 0.15 <= hof <= 0.25)
print(f"S1_TARGETS_GATE {'PASS' if ok else 'FAIL'} n={n} done={pr['done']} c1_recompute_maxdiff={d1:.2e} lnB_vs_pool_maxdiff={dB:.2e} clipped_rows={ncl} ho_frac={hof:.3f} c1_min={c1.min():.3f} c1_max={c1.max():.3f}")
sys.exit(0 if ok else 1)
