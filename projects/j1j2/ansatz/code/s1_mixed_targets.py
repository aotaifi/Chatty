"""s1_mixed_targets.py: stage 2 of PLAN.md 'MIXED f32/f64 POOL TARGETS': MIXED pool targets for all rows of the f64 S1 targets (same rows, partners, order).
usage: JAX_DEFAULT_MATMUL_PRECISION=highest python s1_mixed_targets.py F64_TARGETS_DIR OUTDIR [--chunk 500] [--blk 30000] [--u_cut 0.05] [--e_cut 1e-3] [--e_coef 1e-5]
Row table (pool_row, words, lnB, ho, chain, src, fileid, meta.json) is copied from F64_TARGETS_DIR (identical rows by construction).  Per block of --blk rows: f32 lemma on all rows (s1_mixed_check.py lemma('f32'): pp2_lemma._one_j with params.cast('f32'), TF32 off), host float64 post-processing
(S.inputs_from_lemma, D0_of, c1_from_inputs: production code), per-row u_f32 and e = e_coef |alpha| sum_b |H_b r_b| / |u_f32|; rows with |u_f32| < u_cut or e > e_cut or non-finite are recomputed with the f64 lemma (same code as s1_targets.py) and overwrite the row.
Output (OUTDIR, same arrays as s1_targets.py, memmaps, resumable by block): lr, sg, c1, EL, D0, lBre, nclip + flagged (bool), u_f32 (f64 copy of the f32-pass u), e_pred; progress.json; 'S1_MIXED_TARGETS DONE ...' final line (wall of the build loop, rows/s, f64 fraction)."""
import os, sys, json, time, argparse, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import pp2_lemma as PL
import jax, jax.numpy as jnp

ap = argparse.ArgumentParser(); ap.add_argument('f64dir'); ap.add_argument('out'); ap.add_argument('--chunk', type=int, default=500); ap.add_argument('--blk', type=int, default=30000)
ap.add_argument('--u_cut', type=float, default=0.05); ap.add_argument('--e_cut', type=float, default=1e-3); ap.add_argument('--e_coef', type=float, default=1e-5); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); D = a.f64dir; CH = a.chunk
T0 = time.time(); log = lambda m: print(f'[mixedT {time.time() - T0:7.1f}s] {m}', flush=True)
assert os.environ.get('JAX_DEFAULT_MATMUL_PRECISION') == 'highest', 'TF32 must be off: set JAX_DEFAULT_MATMUL_PRECISION=highest'
meta = json.load(open(f'{D}/meta.json')); n = meta['n']
if a.limit: n = min(n, a.limit)
words = np.load(f'{D}/words.npy', mmap_mode='r')
alpha, E, w = S.load_consts(); p = S.load_B0(); P32 = p.cast('f32'); P64 = p.cast('f64'); BI, BJ, HW = S.BI, S.BJ, S.HW
mm = lambda name, dt, shp: np.lib.format.open_memmap(f'{a.out}/{name}.npy', mode=('r+' if os.path.exists(f'{a.out}/{name}.npy') else 'w+'), dtype=dt, shape=shp)
pr = f'{a.out}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) else 0
for k in ('pool_row', 'ho', 'chain', 'src', 'fileid', 'words', 'lnB'):
    if not os.path.exists(f'{a.out}/{k}.npy'): shutil.copyfile(f'{D}/{k}.npy', f'{a.out}/{k}.npy')
m2 = dict(meta); m2.update(mixed=dict(source_targets=D, u_cut=a.u_cut, e_cut=a.e_cut, e_coef=a.e_coef, chunk=CH, blk=a.blk, matmul_precision='highest', code_sha256=S.sha256(os.path.abspath(__file__)), lib_sha256=S.sha256(S.__file__), devices=str(jax.devices())))
json.dump(m2, open(f'{a.out}/meta.json', 'w'), indent=1)
A = dict(lr=mm('lr', np.float64, (n, S.NB)), sg=mm('sg', np.int8, (n, S.NB)), c1=mm('c1', np.float64, (n,)), EL=mm('EL', np.float64, (n,)), D0=mm('D0', np.float64, (n,)), lBre=mm('lBre', np.float64, (n,)), nclip=mm('nclip', np.int32, (n,)),
         flagged=mm('flagged', np.bool_, (n,)), u_f32=mm('u_f32', np.float64, (n,)), e_pred=mm('e_pred', np.float64, (n,)))


def lemma(dtype, X):
    """as s1_mixed_check.py: lemma on rows X in chunks of CH (padded by repeating the last row), outputs complex128 numpy"""
    pc = P32 if dtype == 'f32' else P64; rd = jnp.float32 if dtype == 'f32' else jnp.float64; lBs, rs = [], []
    for i in range(0, len(X), CH):
        Xc = X[i:i + CH]; m = len(Xc)
        if m < CH: Xc = np.concatenate([Xc, np.repeat(Xc[-1:], CH - m, 0)])
        o = PL._one_j(pc, jnp.asarray(Xc, rd)); lBs.append(np.asarray(o[0])[:m].astype(np.complex128)); rs.append(np.asarray(o[1])[:m].astype(np.complex128))
    return np.concatenate(lBs), np.concatenate(rs)


def post(X, lB, r, m1):
    lr, sg, nclip = S.inputs_from_lemma(X, lB, r, m1); D0 = S.D0_of(X); c1_, EL, u = S.c1_from_inputs(lr, sg, D0, alpha, E)
    valid = X[:, BI] != X[:, BJ]; hr = (valid * np.abs(HW)[None, :] * np.abs(r)).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'): e = a.e_coef * abs(alpha) * hr / np.abs(u)
    return dict(lr=lr, sg=sg, c1=c1_, EL=EL, u=u, e=e, nclip=nclip, D0=D0)


m32, m64 = S.M1SignLocal(p, w), S.M1SignLocal(p, w)
w0 = S.unpack_words(np.asarray(words[:CH])).astype(np.float64); lemma('f32', w0); lemma('f64', w0)      # compile both shapes before the timed loop
log(f'start host {os.uname().nodename} devices {jax.devices()} n {n} chunk {CH} blk {a.blk} resume from {done}; matmul precision highest')
tl = time.time(); nd0 = done; t32 = t64 = 0.0; nfl = int(A['flagged'][:done].sum()) if done else 0
for i in range(done, n, a.blk):
    j = min(n, i + a.blk); X = S.unpack_words(np.asarray(words[i:j])).astype(np.float64)
    t = time.perf_counter(); lB, r = lemma('f32', X); R = post(X, lB, r, m32); t32 += time.perf_counter() - t
    au = np.abs(R['u']); bad = ~(np.isfinite(R['u']) & np.isfinite(R['e']) & np.isfinite(R['c1'])); fl = (au < a.u_cut) | (R['e'] > a.e_cut) | bad
    A['u_f32'][i:j] = R['u']; A['e_pred'][i:j] = R['e']; A['flagged'][i:j] = fl
    t = time.perf_counter()
    if fl.any():
        k = np.nonzero(fl)[0]; lB6, r6 = lemma('f64', X[k]); R6 = post(X[k], lB6, r6, m64)
        for key in ('lr', 'sg', 'c1', 'EL', 'D0', 'nclip'): R[key][k] = R6[key]
    t64 += time.perf_counter() - t; nfl += int(fl.sum())
    lBre = lB.real.copy()
    if fl.any(): lBre[k] = lB6.real
    A['lr'][i:j] = R['lr']; A['sg'][i:j] = R['sg']; A['c1'][i:j] = R['c1']; A['EL'][i:j] = R['EL']; A['D0'][i:j] = R['D0']; A['lBre'][i:j] = lBre; A['nclip'][i:j] = R['nclip']
    for v in A.values(): v.flush()
    json.dump(dict(done=j, sec=time.time() - T0), open(pr, 'w'))
    log(f'PROGRESS {j}/{n} rows loop {time.time() - tl:.0f}s rows_per_s {(j - nd0) / (time.time() - tl):.0f} f64 rows {nfl} ({nfl / j:.4f}) t32 {t32:.0f}s t64 {t64:.0f}s')
loop = time.time() - tl
json.dump(dict(done=n, sec=time.time() - T0, loop_sec=loop, t32=t32, t64=t64, n_flagged=nfl, final=1), open(pr, 'w'))
bad = int((~np.isfinite(A['c1'][:])).sum())
log(f'S1_MIXED_TARGETS DONE n={n} wall_total={time.time() - T0:.0f}s loop={loop:.0f}s (f32 {t32:.0f}s f64 {t64:.0f}s) rows_per_s={(n - nd0) / loop:.0f} f64_rows={nfl} frac={nfl / n:.4f} nonfinite_c1={bad} guard32={m32.n_fallback}/{m32.n_checked} guard64={m64.n_fallback}/{m64.n_checked}')
