#!/usr/bin/env python3
"""s2_recheck.py OUTJSON [--targets_out DIR] [--sub NPZ] [--log targets.log]: independent check of the written round-2 targets (job 4592975; its audit summary was lost to a NameError after the last row, amp lead's decision: replaced by this recheck).
(i) UNIFORM: n_uniform rows drawn uniformly from the 450,049 (seed fixed), E_L[psi_1] recomputed on the ONE-SWAP lemma path (f64, no two-swap, audit 0) and compared with the stored EL1: relative difference |dE|/max(1,|E|) must be <= 2e-5.
(ii) REPAIRED: the repaired rows are not logged (targets.log holds only the cumulative count every 5120 rows).  The windows with the largest log increments (plus the first window, which holds the old failing chunk 21504:21760) are re-run through the SAME two-swap + guard (tolerance 5e-6, 256-row chunks aligned as in the job, which resumed at 20480) with the monitor,
 which identifies the rows the guard redid; their stored EL1 is compared with the one-swap recomputation: <= 1e-9.  Also the recomputed two-swap EL against the stored one (determinism).
Plus: no NaN/inf in EL1, r1x, lnBre, nanti; row count 450,049."""
import os, sys, json, re, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
S1 = os.environ.get('S2_STAGE1', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1')
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--targets_out', required=True); ap.add_argument('--sub', required=True); ap.add_argument('--log', default=''); ap.add_argument('--theta1', default=f'{S1}/fit_lin_s1/theta_last.npy')
ap.add_argument('--seed', type=int, default=77); ap.add_argument('--n_uniform', type=int, default=2000); ap.add_argument('--max_windows', type=int, default=12); ap.add_argument('--maxsec_uniform', type=float, default=1200); ap.add_argument('--resume_at', type=int, default=20480); ap.add_argument('--win', type=int, default=5120)
a = ap.parse_args(); log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
import jax
if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('no CUDA device')
import s1_8x8_lib as S1L, s2_lib as L
SUB = np.load(a.sub); IDX = SUB['idx']; n = len(IDX); words = np.load(f'{S1}/targets/words.npy', mmap_mode='r')
EL = np.load(f'{a.targets_out}/EL1.npy'); R1 = np.load(f'{a.targets_out}/r1x.npy'); LB = np.load(f'{a.targets_out}/lnBre.npy'); NA = np.load(f'{a.targets_out}/nanti.npy')
res = dict(rows=int(len(EL)), rows_expected=int(n), finite={k: bool(np.isfinite(v).all()) for k, v in (('EL1', EL), ('r1x', R1), ('lnBre', LB), ('nanti', NA))}, seed=a.seed)
rel = lambda x, ref: np.abs(x - ref) / np.maximum(1.0, np.abs(ref))
X_of = lambda ids: S1L.unpack_words(np.asarray(words[IDX[ids]])).astype(np.int8)
B1 = L.Builder8(a.theta1, wchunk=256, tswc=32, audit=0, audit_tol=1e-11, ratios='oneswap')
def oneswap(ids, bs=16, maxsec=1e18):
    out = []; t0 = time.time()
    for i in range(0, len(ids), bs):
        q = ids[i:i + bs]; X = X_of(q); pad = bs - len(q)
        if pad: X = np.concatenate([X, np.repeat(X[:1], pad, 0)])
        out.append(B1.eval_rows(X)['EL'][:len(q)])
        if time.time() - t0 > maxsec: break
    return np.concatenate(out)
# ---- (ii) repaired rows
if a.log:
    prog = [(int(m.group(1)), int(m.group(2))) for m in (re.search(r'PROGRESS (\d+)/\d+ rows .* fallback (\d+)/', l) for l in open(a.log)) if m]
    inc = [(prog[0][1], prog[0][0] - a.win)] + [(prog[k][1] - prog[k - 1][1], prog[k][0] - a.win) for k in range(1, len(prog))]
    inc = [(d, s) for d, s in inc if s >= a.resume_at and s + a.win <= n]; inc.sort(key=lambda x: -x[0]); wins = sorted(set([a.resume_at] + [s for d, s in inc[:a.max_windows]]))
else: wins = [a.resume_at]
res['windows_rerun'] = wins; res['log_total_repaired'] = prog[-1][1] if a.log else None
B2 = L.Builder8(a.theta1, wchunk=256, tswc=32, audit=2, audit_tol=5e-6)
rep = []; det = 0.0; t0 = time.time()
for s in wins:
    for i in range(s, s + a.win, 256):
        ids = np.arange(i, min(i + 256, n)); X = X_of(ids)
        if len(ids) < 256: break
        B2.g._mon = None; o = B2.eval_rows(X); det = max(det, float(np.max(rel(o['EL'], EL[ids])))); mon = B2.g._mon
        if mon and mon['n_bad']: rep += (ids[mon['bad_idx']]).tolist()
    log(f'window {s}: repaired so far {len(rep)} ({time.time() - t0:.0f}s)')
res['repaired_rows_found'] = len(rep); res['rerun_vs_stored_max_rel'] = det
if rep:
    r = oneswap(np.asarray(rep), bs=8); d = rel(EL[rep], r); res['ii_repaired'] = dict(n=len(rep), max_rel=float(d.max()), median_rel=float(np.median(d)))
else: res['ii_repaired'] = dict(n=0, max_rel=None)
# ---- (i) uniform
ids = np.sort(np.random.default_rng(a.seed).choice(n, a.n_uniform, replace=False)); t0 = time.time(); r = oneswap(ids, bs=16, maxsec=a.maxsec_uniform); k = len(r); d = rel(EL[ids[:k]], r)
res['i_uniform'] = dict(n_requested=a.n_uniform, n_done=k, max_rel=float(d.max()), p99_rel=float(np.percentile(d, 99)), median_rel=float(np.median(d)), sec=time.time() - t0)
json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res, indent=1)); log('S2_RECHECK DONE')
