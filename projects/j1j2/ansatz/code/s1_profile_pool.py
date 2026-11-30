"""s1_profile_pool.py: MEASURE-only profile of the 8x8 S1 pool-target build (s1_targets.py), no change to production code.
usage: python s1_profile_pool.py OUTDIR [--rows 20000] [--chunk 500] [--budget 1100]
Stages (each writes OUTDIR/profile_<stage>.json as soon as it is done):
  startup : import/jax init, pool npz load, bulk load (40 files), selection, load_B0, first-call compile
  loop    : s1_targets' loop on --rows rows (evenly spaced over the selection), per-chunk split: unpack, H2D, lemma kernel (block_until_ready), D2H,
            inputs_from_lemma (log/clip, M1 sign), D0, c1, memmap writes; plus a plain PL.one_swap_ratios total as a cross-check
  sweep   : lemma kernel time vs chunk (250..16384), f64 and f32 (time only, block_until_ready, median of reps)
  inverse : per-config O(N^3) part (gather M, slogdet, inv, T/S/W matmuls) vs the one-swap update part, f64, chunk 1000
GPU utilisation: sampled by nvidia-smi in the launcher (gpu_util.csv).  A 'call' = one configuration (256 bonds)."""
import os, sys, json, time, argparse, functools
t_import0 = time.time()
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
import s1_8x8_lib as S
import pp2_lemma as PL
import jax.numpy as jnp
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--rows', type=int, default=20000); ap.add_argument('--chunk', type=int, default=500)
ap.add_argument('--budget', type=float, default=1100.0); ap.add_argument('--pool', default=S.POOL); ap.add_argument('--bulkdir', default='/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x/prod')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T0 = time.time(); log = lambda m: print(f'[prof {time.time() - T0:7.1f}s] {m}', flush=True)
dump = lambda name, d: json.dump(d, open(f'{a.out}/profile_{name}.json', 'w'), indent=1)
blk = lambda x: jax.block_until_ready(x)
# ------------------------------------------------------------------ startup (same reads as s1_targets.py)
st = {}; st['import_jax_s'] = time.time() - t_import0; t = time.time(); dev = jax.devices(); st['devices'] = str(dev); st['device_init_s'] = time.time() - t
t = time.time(); assert S.sha256(a.pool) == S.POOL_SHA; st['pool_sha256_s'] = time.time() - t
t = time.time(); z = np.load(a.pool); chain = z['chain']; ho = z['ho']; words = z['x']; lnBp = z['lnB_x']; st['pool_npz_load_s'] = time.time() - t
rng = np.random.default_rng(1); t = time.time()
sel = np.concatenate([np.nonzero(chain == 0)[0], np.nonzero(chain == 1)[0]]); c2 = np.nonzero(chain == 2)[0]
sel = np.sort(np.concatenate([sel, rng.choice(c2, max(0, 1000000 - len(sel)), replace=False)])); med = float(z['med2lnB']); st['select_s'] = time.time() - t
t = time.time(); bw, bl = [], []
for k in range(1, 41):
    q = np.load(f'{a.bulkdir}/out_{k}.npz'); m = q['beta'] == 1.0; bw.append(q['words'][m]); bl.append(q['lnB'][m])
bw = np.concatenate(bw); bl = np.concatenate(bl); bdec = np.floor((2.0 * bl - med) / S.LN10).astype(np.int64); bsel = np.nonzero(bdec >= -1)[0]; st['bulk_load_s'] = time.time() - t
R_words = np.concatenate([words[sel], bw[bsel]]); nrow = len(R_words)
pos = np.unique(np.linspace(0, nrow - 1, a.rows).astype(np.int64)); n = len(pos)
t = time.time(); alpha, E, w = S.load_consts(); p = S.load_B0(); m1 = S.M1SignLocal(p, w); st['load_B0_s'] = time.time() - t
t = time.time(); X0 = S.unpack_words(R_words[pos[:a.chunk]]).astype(np.float64); lB, r = PL.one_swap_ratios(p, X0, 'f64', walker_chunk=a.chunk, return_logB=True); np.asarray(r); st['first_call_compile_plus_run_s'] = time.time() - t
t = time.time(); lB, r = PL.one_swap_ratios(p, X0, 'f64', walker_chunk=a.chunk, return_logB=True); np.asarray(r); st['second_call_run_s'] = time.time() - t
st['startup_total_s'] = time.time() - T0; st['nI_images'] = int(p.lat.nI); st['rows_table'] = nrow; dump('startup', st); log(f'startup {st}')
# ------------------------------------------------------------------ loop: s1_targets' loop with a split per chunk
ch = a.chunk; pd = p.cast('f64'); tm = {k: 0.0 for k in ('unpack', 'h2d', 'kernel', 'd2h', 'cast_params', 'lr_sg_inputs', 'm1_sign', 'D0', 'c1', 'writes', 'total_loop')}
mm = lambda name, dt, shp: np.lib.format.open_memmap(f'{a.out}/{name}.npy', mode='w+', dtype=dt, shape=shp)
A = dict(lr=mm('lr', np.float64, (n, S.NB)), sg=mm('sg', np.int8, (n, S.NB)), c1=mm('c1', np.float64, (n,)), EL=mm('EL', np.float64, (n,)), D0=mm('D0', np.float64, (n,)), lBre=mm('lBre', np.float64, (n,)), nclip=mm('nclip', np.int32, (n,)))
nchunks = 0; tl = time.time()
for i in range(0, n, ch):
    j = min(n, i + ch)
    if j - i < ch: break                                   # whole chunks only (one compile), as the production loop's full chunks
    t0 = time.perf_counter(); X = S.unpack_words(R_words[pos[i:j]]).astype(np.float64); t1 = time.perf_counter()
    pc = p.cast('f64'); blk(jax.tree_util.tree_leaves(pc)); t2 = time.perf_counter()
    Xd = jnp.asarray(X, jnp.float64); blk(Xd); t3 = time.perf_counter()
    out = PL._one_j(pc, Xd); blk(out); t4 = time.perf_counter()
    lB = np.asarray(out[0]); r = np.asarray(out[1]); t5 = time.perf_counter()
    Xa = np.asarray(X); valid = Xa[:, S.BI] != Xa[:, S.BJ]
    with np.errstate(divide='ignore'): lr_raw = np.where(valid, np.log(np.abs(r)), 0.0)
    nclip = int((valid & (np.abs(lr_raw) > S.LN_RHO_MAX)).sum()); lr = np.clip(lr_raw, -S.LN_RHO_MAX, S.LN_RHO_MAX); t6 = time.perf_counter()
    sx = m1.sx(lB); sy = m1.sy(lB, r, Xa.astype(np.float64), valid); sg = np.where(valid, sx[:, None].astype(np.int8) * sy, 0).astype(np.int8); t7 = time.perf_counter()
    D0 = S.D0_of(X); t8 = time.perf_counter()
    c1, EL, u = S.c1_from_inputs(lr, sg, D0, alpha, E); t9 = time.perf_counter()
    A['lr'][i:j] = lr; A['sg'][i:j] = sg; A['c1'][i:j] = c1; A['EL'][i:j] = EL; A['D0'][i:j] = D0; A['lBre'][i:j] = lB.real; A['nclip'][i:j] = nclip
    if nchunks % 20 == 19:
        for v in A.values(): v.flush()
    t10 = time.perf_counter()
    if nchunks > 0:                                        # chunk 0 excluded (warm-up of memmap pages)
        for k, d in (('unpack', t1 - t0), ('cast_params', t2 - t1), ('h2d', t3 - t2), ('kernel', t4 - t3), ('d2h', t5 - t4), ('lr_sg_inputs', t6 - t5), ('m1_sign', t7 - t6), ('D0', t8 - t7), ('c1', t9 - t8), ('writes', t10 - t9), ('total_loop', t10 - t0)): tm[k] += d
    nchunks += 1
rows_timed = (nchunks - 1) * ch; per10k = {k: v * 1e4 / rows_timed for k, v in tm.items()}
# cross-check: plain production call (one_swap_ratios, includes cast+H2D+kernel+D2H) on the same chunks
tp = time.perf_counter(); nrc = 0
for i in range(0, n - ch + 1, ch):
    X = S.unpack_words(R_words[pos[i:i + ch]]).astype(np.float64); lB_, r_ = PL.one_swap_ratios(p, X, 'f64', walker_chunk=ch, return_logB=True); np.asarray(lB_); np.asarray(r_); nrc += ch
plain = (time.perf_counter() - tp)
dump('loop', dict(rows=n, chunk=ch, timed_rows=rows_timed, sec_per_10k_rows=per10k, shares={k: v / per10k['total_loop'] for k, v in per10k.items()},
                  calls_per_s_loop=1e4 / per10k['total_loop'], calls_per_s_kernel_only=1e4 / per10k['kernel'], plain_one_swap_ratios_sec_per_10k=plain * 1e4 / nrc, plain_calls_per_s=nrc / plain,
                  memmap_bytes_per_row=int(S.NB * 8 + S.NB + 8 * 4 + 4)))
log(f'loop sec/10k {per10k}; plain {nrc / plain:.1f} calls/s')
# ------------------------------------------------------------------ inverse vs one-swap update share (f64, chunk 1000)
Xbig = S.unpack_words(R_words[pos]).astype(np.float64); lat = pd.lat; c = 1000; Xc = jnp.asarray(np.resize(Xbig, (c, S.N)), jnp.float64); inv = {}
def timeit(f, *args, reps=5):
    blk(f(*args)); ts = []
    for _ in range(reps): t = time.perf_counter(); blk(f(*args)); ts.append(time.perf_counter() - t)
    return float(np.median(ts))
f_prep0 = jax.jit(lambda pp, X: jax.vmap(lambda s: PL._prep_one(pp, s, False))(X))                       # argsort, RBM theta, slogdet (no inverse)
f_prep1 = jax.jit(lambda pp, X: jax.vmap(lambda s: PL._prep_one(pp, s, True))(X))                        # + inv, T, S, W
def _amps_only(pp, X):
    prs = jax.vmap(lambda s: PL._prep_one(pp, s, True))(X); return jax.vmap(lambda pr: PL._amps(pp, pr))(prs)
f_amps = jax.jit(_amps_only)
inv['prep_nofull_slogdet'] = timeit(f_prep0, pd, Xc); inv['prep_full_slogdet_inv_TSW'] = timeit(f_prep1, pd, Xc); inv['prep_full_plus_amps'] = timeit(f_amps, pd, Xc); inv['one_j_total'] = timeit(PL._one_j, pd, Xc)
# isolated pieces on the (c*nI, n, n) matrices
n_ = lat.n; Z = jnp.asarray(np.random.default_rng(3).standard_normal((c * lat.nI, n_, n_)) + 1j * np.random.default_rng(4).standard_normal((c * lat.nI, n_, n_)) + 4 * np.eye(n_))
f_sl = jax.jit(lambda M: jnp.linalg.slogdet(M)); f_inv = jax.jit(lambda M: jnp.linalg.inv(M)); f_mm = jax.jit(lambda M: (M @ M, M @ M, M @ M @ M))
inv['isolated_slogdet'] = timeit(f_sl, Z, reps=3); inv['isolated_inv'] = timeit(f_inv, Z, reps=3); inv['isolated_3matmul_TSW_like'] = timeit(f_mm, Z, reps=3)
inv['n_half'] = n_; inv['nI'] = lat.nI; inv['chunk'] = c
inv['share_O(N^3)_prep_of_total'] = inv['prep_full_slogdet_inv_TSW'] / inv['one_j_total']; inv['share_update_of_total'] = 1 - inv['share_O(N^3)_prep_of_total']
inv['share_inv_TSW_within_prep'] = (inv['prep_full_slogdet_inv_TSW'] - inv['prep_nofull_slogdet']) / inv['one_j_total']; inv['share_slogdet_etc_within_prep'] = inv['prep_nofull_slogdet'] / inv['one_j_total']
dump('inverse', inv); log(f'inverse {inv}')
# ------------------------------------------------------------------ sweep: lemma kernel throughput vs chunk, f64 and f32
sweep = []
for c in (250, 500, 1000, 2000, 4096, 8192, 16384):
    for dtype in ('f64', 'f32'):
        pdt = p.cast(dtype); rd = jnp.float64 if dtype == 'f64' else jnp.float32
        if time.time() - T0 > a.budget: sweep.append(dict(dtype=dtype, chunk=c, skipped='budget')); continue
        try:
            Xc = jnp.asarray(np.resize(Xbig, (c, S.N)), rd); blk(Xc); t = time.time(); blk(PL._one_j(pdt, Xc)); tc = time.time() - t
            ts = []
            for _ in range(3 if c <= 2000 else 2):
                t = time.perf_counter(); blk(PL._one_j(pdt, Xc)); ts.append(time.perf_counter() - t)
            sweep.append(dict(dtype=dtype, chunk=c, compile_plus_first_s=tc, run_s=float(np.median(ts)), calls_per_s=c / float(np.median(ts))))
        except Exception as e:
            sweep.append(dict(dtype=dtype, chunk=c, error=str(e)[:160]))
        log(f'sweep {sweep[-1]}'); dump('sweep', dict(sweep=sweep))
# f32 vs f64 agreement is NOT checked here (time only)
dump('done', dict(total_s=time.time() - T0)); log('S1_PROFILE DONE')
