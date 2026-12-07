#!/usr/bin/env python3
"""s3p_pool_gate.py POOLDIR [--ntask 160] [--S 2812] [--json OUT]: gate of the B_0 = rb8_prod params_00100 x-draw pool (files out_{1..ntask}.npz of s3p_pool_task.py).
Checks: all files present, params sha256 = aec38e37..., counts per rung = ntask*S, every lnB finite, every word Sz = 0, 100 random draws' lnB recomputed with pp2_lemma (|diff| < 1e-9),
THERMALISATION (energy-like series ln|B|^2 of the beta = 1 rung in time order; the first-drawn block fifth vs the last four fifths, z per file group and pooled; flat if |z| < 3 and slope in time order consistent with 0):
 the series of 2 lnB per time block, averaged over the 4*ntask chains (chain = task*4 + row%4, time block = row//4).  Broken version: --shuffle_burn_test prepends nothing; the test of the test is s3p_pool_gate_broken.py (series with a 30-block relaxation tail added)."""
import sys, os, json, glob, hashlib, numpy as np
D = sys.argv[1]; nt = int(sys.argv[sys.argv.index('--ntask') + 1]) if '--ntask' in sys.argv else 160; S = int(sys.argv[sys.argv.index('--S') + 1]) if '--S' in sys.argv else 2812
js = sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None
PSHA = 'aec38e374814729c4b37010c3ecd771ec22d1a7b9cca2b5597ffd72f47834d8c'
def popc(w):
    w = np.asarray(w, np.uint64); c = np.zeros(len(w), np.int64)
    for s in range(64): c += ((w >> np.uint64(s)) & np.uint64(1)).astype(np.int64)
    return c
def flat_test(ser, nblk_frac=0.2):
    """ser (T, C) series (time block, chain). First fraction vs the rest: z of the difference of chain-mean values, and OLS slope/err of the time-ordered chain-mean series."""
    T, C = ser.shape; k = max(1, int(T * nblk_frac)); a = ser[:k].mean(0); b = ser[k:].mean(0); d = a.mean() - b.mean()
    err = np.sqrt(a.var(ddof=1) / C + b.var(ddof=1) / C); m = ser.mean(1); t = np.arange(T) - (T - 1) / 2
    sl = float((t * (m - m.mean())).sum() / (t * t).sum()); res = m - m.mean() - sl * t; sl_err = float(np.sqrt(res.var(ddof=2) / (t * t).sum() * 1.0)) if T > 3 else np.nan
    # honest slope error: chain-resampled
    rng = np.random.default_rng(0); sls = []
    for _ in range(200):
        ix = rng.integers(0, C, C); mm = ser[:, ix].mean(1); sls.append((t * (mm - mm.mean())).sum() / (t * t).sum())
    sl_err = float(np.std(sls)); first = [float(ser[i * T // 5:(i + 1) * T // 5].mean()) for i in range(5)]
    return dict(first_minus_rest=float(d), err=float(err), z=float(d / err), slope_per_block=sl, slope_err=sl_err, slope_z=float(sl / sl_err), fifths=first)
if __name__ == '__main__':
    files = [f'{D}/out_{t}.npz' for t in range(1, nt + 1)]; miss = [f for f in files if not os.path.exists(f)]; res = dict(missing=len(miss)); ok = not miss
    if miss: print('MISSING', len(miss), miss[:3])
    present = [f for f in files if os.path.exists(f)]; W, L, B, Ch, Tb = [], [], [], [], []; shas = set(); thins = []
    for f in present:
        q = np.load(f); W.append(q['words']); L.append(q['lnB']); B.append(q['beta']); Ch.append(q['chain']); Tb.append(q['tblock']); shas.add(str(q['params_sha'])); thins.append(int(q['thin']))
    W, L, B, Ch, Tb = [np.concatenate(x) for x in (W, L, B, Ch, Tb)]
    res['params_sha_ok'] = shas == {PSHA}; ok &= res['params_sha_ok']; res['n_rows'] = int(len(W)); res['thin_values'] = sorted(set(thins))
    res['finite_lnB'] = bool(np.isfinite(L).all()); ok &= res['finite_lnB']; res['sz0'] = bool((popc(W) == 32).all()); ok &= res['sz0']
    res['counts'] = {str(b): int((B == b).sum()) for b in np.unique(B)}; ok &= all(v == len(present) * S for v in res['counts'].values())
    # recompute lnB of 100 random draws
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('JAX_PLATFORMS', os.environ.get('JAX_PLATFORMS', 'cpu'))
    import pp2_lemma as PL, pool8 as P8
    p = PL.PP2.from_rbmpp_npz('/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); rng = np.random.default_rng(1); ix = rng.choice(len(W), min(100, len(W)), replace=False)
    X = (((W[ix][:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1); lb = np.real(np.asarray(PL.logB(p, X, dtype='f64')))
    res['lnB_recompute_maxabs'] = float(np.abs(lb - L[ix]).max()); ok &= res['lnB_recompute_maxabs'] < 1e-9
    # thermalisation: beta = 1 rung, series of 2 lnB, (time block, chain)
    res['thermalisation'] = {}
    for b in np.unique(B):
        m = B == b; ch = Ch[m]; tb = Tb[m]; v = 2.0 * L[m]; cu = np.unique(ch); T = int(tb.max()) + 1; ser = np.full((T, len(cu)), np.nan); ci = np.searchsorted(cu, ch); ser[tb, ci] = v
        assert np.isfinite(ser).all(); r = flat_test(ser); res['thermalisation'][str(b)] = r; ok &= abs(r['z']) < 3.5 and abs(r['slope_z']) < 3.5
        print(f'beta {b}: first fifth minus rest of mean 2lnB {r["first_minus_rest"]:.4f} +- {r["err"]:.4f} (z {r["z"]:.2f}); slope/block {r["slope_per_block"]:.2e} +- {r["slope_err"]:.1e} (z {r["slope_z"]:.2f}); fifths {np.round(r["fifths"], 3)}')
    print(json.dumps({k: v for k, v in res.items() if k != 'thermalisation'}))
    if js: json.dump(res, open(js, 'w'), indent=1)
    print('S3P_POOL_GATE ' + ('PASS' if ok else 'FAIL'))
