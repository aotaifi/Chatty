"""s1_targets_f32.py: COPY of s1_targets.py with the lemma in float32 (step 1b of PLAN.md PI task 10x faster tests; s1_targets.py untouched).  What is f32: pp2_lemma.one_swap_ratios(p, X, 'f32', return_logB=True) (params complex64, X float32, whole lemma); lB, r are upcast to complex128 and everything after (ln|r|, M1 sign with GUARD --guard, D0, E_L sum, c1) is the float64 production code.  Extra flags: --guard (default 1e-8), --nlimit.
pool targets for the 8x8 S1 copy: per-row lemma inputs (ln|rho_b|, s(x)s(y_b)) and c1 = ln|1 + alpha (E_L[g] - E)| for the selected pool configurations.
usage: python s1_targets.py OUTDIR [--n 1000000] [--chunk 256] [--known10k] [--limit N] [--bench N]
Selection (deterministic, seed 1) = TAIL (pool_s2b, decades -2..-9) + BULK (pool_x/prod/out_{1..40}.npz beta = 1 draws of decades >= -1, 'src' 1; held out BY FILE: files 36-40).  TAIL: all beta = 1 rows (chain 0) + all beta = 1/2 rows (chain 1) + a random subset of the beta = 1/4 rows up to --n rows, sorted by pool row.  Held-out flag = pool 'ho' (orbit hash).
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
ap.add_argument('--known10k', action='store_true'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--log_every', type=int, default=20); ap.add_argument('--pool', default=S.POOL); ap.add_argument('--bulkdir', default='/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod'); ap.add_argument('--ho_files_from', type=int, default=36); ap.add_argument('--guard', type=float, default=1e-8)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t0 = time.time(); log = lambda m: print(m, flush=True)
assert S.sha256(a.pool) == S.POOL_SHA, 'pool sha mismatch'
z = np.load(a.pool); chain = z['chain']; ho = z['ho']; words = z['x']; lnBp = z['lnB_x']; S_all = len(words)
rng = np.random.default_rng(1)
sel = np.concatenate([np.nonzero(chain == 0)[0], np.nonzero(chain == 1)[0]]); c2 = np.nonzero(chain == 2)[0]
nrest = max(0, a.n - len(sel)); sel = np.sort(np.concatenate([sel, rng.choice(c2, nrest, replace=False)]))
# bulk: beta = 1 draws of pool_x/prod, decades >= -1 (decade origin = pool_s2b's med2lnB)
med = float(z['med2lnB']); bw, bl, bf = [], [], []; px_counts = {}
for t in range(1, 41):
    q = np.load(f'{a.bulkdir}/out_{t}.npz'); m = q['beta'] == 1.0; bw.append(q['words'][m]); bl.append(q['lnB'][m]); bf.append(np.full(int(m.sum()), t, np.int16))
bw = np.concatenate(bw); bl = np.concatenate(bl); bf = np.concatenate(bf); bdec = np.floor((2.0 * bl - med) / S.LN10).astype(np.int64)
for d, c in zip(*np.unique(bdec, return_counts=True)): px_counts[int(d)] = int(c)
bsel = np.nonzero(bdec >= -1)[0]
# unified row table: tail rows then bulk rows
T_words = words[sel]; T_lnB = lnBp[sel]; T_ho = ho[sel]; T_ch = chain[sel].astype(np.int8); T_src = np.zeros(len(sel), np.int8); T_file = np.zeros(len(sel), np.int16)
B_words = bw[bsel]; B_lnB = bl[bsel]; B_ho = bf[bsel] >= a.ho_files_from; B_ch = np.zeros(len(bsel), np.int8); B_src = np.ones(len(bsel), np.int8); B_file = bf[bsel]
R_words = np.concatenate([T_words, B_words]); R_lnB = np.concatenate([T_lnB, B_lnB]); R_ho = np.concatenate([T_ho, B_ho]); R_ch = np.concatenate([T_ch, B_ch]); R_src = np.concatenate([T_src, B_src]); R_file = np.concatenate([T_file, B_file])
R_prow = np.concatenate([sel, bsel.astype(np.int64)])
if a.known10k:
    pos = np.sort(np.random.default_rng(2026).choice(len(R_words), 10000, replace=False)); np.save(f'{a.out}/positions.npy', pos)
else: pos = np.arange(len(R_words))
if a.limit: pos = pos[:a.limit]
rows = pos; n = len(rows); ho = R_ho; words = R_words; lnBp = R_lnB; chain = R_ch; sel_all = sel
log(f'[s1_targets] start {time.ctime()} host {os.uname().nodename} devices {jax.devices()} selected {n} (tail {int((R_src[rows] == 0).sum())}, bulk {int((R_src[rows] == 1).sum())}) of pool {S_all}; ho rows {int(ho[rows].sum())}; chain counts {np.bincount(chain[rows])}')
alpha, E, w = S.load_consts(); p = S.load_B0(); m1 = S.M1SignLocal(p, w); m1.GUARD = a.guard
mm = lambda name, dt, shp: np.lib.format.open_memmap(f'{a.out}/{name}.npy', mode=('r+' if os.path.exists(f'{a.out}/{name}.npy') else 'w+'), dtype=dt, shape=shp)
pr = f'{a.out}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) else 0
A = dict(pool_row=mm('pool_row', np.int64, (n,)), ho=mm('ho', np.bool_, (n,)), chain=mm('chain', np.int8, (n,)), src=mm('src', np.int8, (n,)), fileid=mm('fileid', np.int16, (n,)), words=mm('words', np.uint64, (n,)), lnB=mm('lnB', np.float64, (n,)), lr=mm('lr', np.float64, (n, S.NB)), sg=mm('sg', np.int8, (n, S.NB)),
         c1=mm('c1', np.float64, (n,)), EL=mm('EL', np.float64, (n,)), D0=mm('D0', np.float64, (n,)), lBre=mm('lBre', np.float64, (n,)), nclip=mm('nclip', np.int32, (n,)))
if done == 0:
    A['pool_row'][:] = R_prow[rows]; A['words'][:] = words[rows]; A['lnB'][:] = lnBp[rows]; A['ho'][:] = ho[rows]; A['chain'][:] = chain[rows]; A['src'][:] = R_src[rows]; A['fileid'][:] = R_file[rows]
    json.dump(dict(alpha=alpha, E=E, w=[w.real, w.imag], pool=a.pool, pool_sha256=S.POOL_SHA, params=S.PROD8, params_sha256=S.PROD8_SHA, consts=S.CONSTS, consts_sha256=S.sha256(S.CONSTS), n=n, seed=1, known10k=a.known10k,
                   lemma_dtype='f32', guard=a.guard, code_sha256=S.sha256(os.path.abspath(__file__)), lib_sha256=S.sha256(S.__file__), devices=str(jax.devices()), med2lnB=med, px_decade_counts=px_counts, bulkdir=a.bulkdir, ho_files_from=a.ho_files_from, n_tail=int((R_src[rows] == 0).sum()), n_bulk=int((R_src[rows] == 1).sum())), open(f'{a.out}/meta.json', 'w'), indent=1)
else: log(f'[s1_targets] resume from {done}')
tl = time.time(); ndone0 = done; k = 0
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); X = S.unpack_words(words[rows[i:j]]).astype(np.float64)
    lB, r = PL.one_swap_ratios(p, X, 'f32', walker_chunk=a.chunk, return_logB=True); lB = np.asarray(lB).astype(np.complex128); r = np.asarray(r).astype(np.complex128)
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
