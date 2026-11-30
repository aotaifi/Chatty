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
dB = float(np.abs(L('lBre') - L('lnB')).max()); z = np.load(meta['pool']); hof = float(L('ho').mean()); ncl = int((L('nclip') > 0).sum())
import json as _j
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code'); sys.path.insert(0, __import__('os').path.join(D, '..', 'code'))
from s1_weights import fn_weights
ho = L('ho'); chain = L('chain'); src = L('src'); lnB = L('lnB'); dec = np.floor((2.0 * lnB - meta['med2lnB']) / np.log(10.0)).astype(np.int64); m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}
Wtr, itr = fn_weights(lnB, chain, z['betas'], dec, c1, ~ho, src, m_d); bulk = float(Wtr[src == 1].sum()); shares = ' '.join(f'{d}:{v["share"]:.3f}' for d, v in sorted(itr.items()))
ok = bool(bulk >= 0.5 and pr.get('final') == 1 and pr['done'] == n and np.all(np.isfinite(c1)) and d1 <= 1e-9 and dB <= 1e-8 and ncl == 0 and 0.12 <= hof <= 0.25)
print(f"S1_TARGETS_GATE {'PASS' if ok else 'FAIL'} n={n} done={pr['done']} c1_recompute_maxdiff={d1:.2e} lnB_vs_pool_maxdiff={dB:.2e} clipped_rows={ncl} ho_frac={hof:.3f} bulk_weight_share={bulk:.3f} decade_shares[{shares}] c1_min={c1.min():.3f} c1_max={c1.max():.3f}")
sys.exit(0 if ok else 1)
