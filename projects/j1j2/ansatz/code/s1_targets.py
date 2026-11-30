"""s1_targets.py: pool targets for the 8x8 S1 copy: per-row lemma inputs (ln|rho_b|, s(x)s(y_b)) and c1 = ln|1 + alpha (E_L[g] - E)| for the selected pool configurations.
usage: python s1_targets.py OUTDIR [--n 1000000] [--chunk 256] [--known10k] [--limit N] [--bench N]
Selection (deterministic, seed 1): all beta = 1 rows (chain 0) + all beta = 1/2 rows (chain 1) + a random subset of the beta = 1/4 rows up to --n rows, sorted by pool row.  Held-out flag = pool 'ho' (orbit hash).
--known10k: instead 10000 random rows of that selection (positions saved), for the known case (s1_known_case.py), written to OUTDIR as the same arrays.
Output (OUTDIR, np.lib.format memmaps, resumable: progress.json holds the number of finished rows; a restart continues from there):
  pool_row.npy (n,) int64, words.npy (n,) uint64, lnB.npy (n,) f64 (pool's), lr.npy (n,256) f64, sg.npy (n,256) int8, c1.npy, EL.npy, D0.npy (n,) f64, lBre.npy (recomputed Re ln B, f64), nclip.npy, meta.json
Prints 'PROGRESS i/n rows elapsed ... calls/s' every --log_every chunks; the last line 'S1_TARGETS DONE n=... sec=... calls_per_s=...'.  A 'call' = one one_swap_ratios evaluation of one configuration (all 256 bonds)."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import pp2_lemma as PL
import jax

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--n', type=int, default=1000000); ap.add_argument('--chunk', type=int, default=256)
ap.add_argument('--known10k', action='store_true'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--log_every', type=int, default=20); ap.add_argument('--pool', default=S.POOL)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t0 = time.time(); log = lambda m: print(m, flush=True)
assert S.sha256(a.pool) == S.POOL_SHA, 'pool sha mismatch'
z = np.load(a.pool); chain = z['chain']; ho = z['ho']; words = z['x']; lnBp = z['lnB_x']; S_all = len(words)
rng = np.random.default_rng(1)
sel = np.concatenate([np.nonzero(chain == 0)[0], np.nonzero(chain == 1)[0]]); c2 = np.nonzero(chain == 2)[0]
nrest = max(0, a.n - len(sel)); sel = np.sort(np.concatenate([sel, rng.choice(c2, nrest, replace=False)]))
if a.known10k:
    pos = np.sort(np.random.default_rng(2026).choice(len(sel), 10000, replace=False)); rows = sel[pos]; np.save(f'{a.out}/positions.npy', pos)
else: rows = sel
if a.limit: rows = rows[:a.limit]
n = len(rows); log(f'[s1_targets] start {time.ctime()} host {os.uname().nodename} devices {jax.devices()} selected {n} of pool {S_all}; ho rows {int(ho[rows].sum())}; chain counts {np.bincount(chain[rows])}')
alpha, E, w = S.load_consts(); p = S.load_B0(); m1 = S.M1SignLocal(p, w)
mm = lambda name, dt, shp: np.lib.format.open_memmap(f'{a.out}/{name}.npy', mode=('r+' if os.path.exists(f'{a.out}/{name}.npy') else 'w+'), dtype=dt, shape=shp)
pr = f'{a.out}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) else 0
A = dict(pool_row=mm('pool_row', np.int64, (n,)), words=mm('words', np.uint64, (n,)), lnB=mm('lnB', np.float64, (n,)), lr=mm('lr', np.float64, (n, S.NB)), sg=mm('sg', np.int8, (n, S.NB)),
         c1=mm('c1', np.float64, (n,)), EL=mm('EL', np.float64, (n,)), D0=mm('D0', np.float64, (n,)), lBre=mm('lBre', np.float64, (n,)), nclip=mm('nclip', np.int32, (n,)))
if done == 0:
    A['pool_row'][:] = rows; A['words'][:] = words[rows]; A['lnB'][:] = lnBp[rows]
    json.dump(dict(alpha=alpha, E=E, w=[w.real, w.imag], pool=a.pool, pool_sha256=S.POOL_SHA, params=S.PROD8, params_sha256=S.PROD8_SHA, consts=S.CONSTS, consts_sha256=S.sha256(S.CONSTS), n=n, seed=1, known10k=a.known10k,
                   code_sha256=S.sha256(os.path.abspath(__file__)), lib_sha256=S.sha256(S.__file__), devices=str(jax.devices())), open(f'{a.out}/meta.json', 'w'), indent=1)
else: log(f'[s1_targets] resume from {done}')
tl = time.time(); ndone0 = done; k = 0
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); X = S.unpack_words(words[rows[i:j]]).astype(np.float64)
    lB, r = PL.one_swap_ratios(p, X, 'f64', walker_chunk=a.chunk, return_logB=True); lB = np.asarray(lB); r = np.asarray(r)
    lr, sg, nclip = S.inputs_from_lemma(X, lB, r, m1); D0 = S.D0_of(X); c1, EL, u = S.c1_from_inputs(lr, sg, D0, alpha, E)
    A['lr'][i:j] = lr; A['sg'][i:j] = sg; A['c1'][i:j] = c1; A['EL'][i:j] = EL; A['D0'][i:j] = D0; A['lBre'][i:j] = lB.real; A['nclip'][i:j] = nclip
    k += 1
    if k % a.log_every == 0 or j == n:
        for v in A.values(): v.flush()
        json.dump(dict(done=j, sec=time.time() - t0), open(pr, 'w'))
        log(f'[s1_targets] PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s calls_per_s {(j - ndone0) / (time.time() - tl):.1f} guard {m1.n_fallback}/{m1.n_checked}')
for v in A.values(): v.flush()
json.dump(dict(done=n, sec=time.time() - t0, final=1), open(pr, 'w'))
bad = int((~np.isfinite(A['c1'][:])).sum())
log(f'S1_TARGETS DONE n={n} sec={time.time() - t0:.0f} calls_per_s={(n - ndone0) / (time.time() - tl):.1f} nonfinite_c1={bad} clipped_rows={int((A["nclip"][:] > 0).sum())} guard={m1.n_fallback}/{m1.n_checked}')
