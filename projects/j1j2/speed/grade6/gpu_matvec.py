#!/usr/bin/env python3
"""gpu_matvec.py OUT : time the FN matvec K @ x (K = kept-hop CSR of the 6x6 table, as in bond_split.build; 15.8M rows) on CPU (scipy CSR, 1 vector and 3 columns,
the two shapes lobpcg uses) and on the A40 with jax (chunked gather + segment_sum, and BCOO via cuSPARSE). Time only; correctness = max |y_gpu - y_cpu| / max |y_cpu|."""
import os, sys, time, json
sys.dont_write_bytecode = True
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import numpy as np
import bond_split as BS
T0 = time.time(); R = dict(host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'))
def dump(): json.dump(R, open(f'{OUT}/gpu_matvec.json', 'w'), indent=1, default=float)
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n)
t = time.time(); K, Vm, D0 = BS.build(n, s); R['build_sec'] = time.time() - t; R['K_nnz'] = int(K.nnz); log(f'built K nnz {K.nnz}'); del Vm
rng = np.random.default_rng(1); x = rng.standard_normal(D); X3 = rng.standard_normal((D, 3))
def tm(f, k=5):
    ts = []
    for _ in range(k): a = time.time(); y = f(); ts.append(time.time() - a)
    return ts, y
ts, ycpu = tm(lambda: K @ x); R['cpu_matvec_1col_sec'] = ts; log(f'CPU K@x {ts}')
ts3, _ = tm(lambda: K @ X3, 3); R['cpu_matmat_3col_sec'] = ts3; log(f'CPU K@X(3 cols) {ts3}')
dump()
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True); R['device'] = str(jax.devices()[0]); log(f'jax {jax.__version__} {R["device"]}')
if 'cuda' not in R['device'].lower() and 'gpu' not in R['device'].lower(): R['error'] = 'no GPU'; dump(); sys.exit(2)
R['gpu_mem_total_GB'] = jax.devices()[0].memory_stats().get('bytes_limit', 0) / 1e9
ip = K.indptr; NCH = 8; tgt = K.nnz / NCH; bounds = [0]
cuts = np.searchsorted(ip, np.arange(1, NCH) * tgt); bounds = [0] + [int(c) for c in cuts] + [D]
t = time.time(); chunks = []
for a, b in zip(bounds[:-1], bounds[1:]):
    lo, hi = int(ip[a]), int(ip[b]); rows = np.repeat(np.arange(b - a, dtype=np.int32), np.diff(ip[a:b + 1]).astype(np.int64))
    chunks.append((jnp.asarray(K.data[lo:hi]), jnp.asarray(K.indices[lo:hi]), jnp.asarray(rows), b - a))
for c in chunks: c[0].block_until_ready()
R['h2d_sec'] = time.time() - t; log(f'host->device {R["h2d_sec"]:.1f}s')
from functools import partial
@partial(jax.jit, static_argnums=3)
def part(d, ci, ri, nr, xv): return jax.ops.segment_sum(d * xv[ci], ri, num_segments=nr, indices_are_sorted=True)
def mv_seg(xd): return jnp.concatenate([part(d, ci, ri, nr, xd) for d, ci, ri, nr in chunks])
xd = jnp.asarray(x); y = mv_seg(xd).block_until_ready()   # compile
ts = []
for _ in range(10): a = time.time(); y = mv_seg(xd).block_until_ready(); ts.append(time.time() - a)
R['gpu_segsum_matvec_sec'] = ts; R['gpu_segsum_relerr'] = float(np.abs(np.asarray(y) - ycpu).max() / np.abs(ycpu).max()); log(f'GPU segment_sum K@x {ts} relerr {R["gpu_segsum_relerr"]:.2e}'); dump()
X3d = jnp.asarray(X3)
@partial(jax.jit, static_argnums=3)
def part3(d, ci, ri, nr, X): return jax.ops.segment_sum(d[:, None] * X[ci], ri, num_segments=nr, indices_are_sorted=True)
try:
    Y = jnp.concatenate([part3(d, ci, ri, nr, X3d) for d, ci, ri, nr in chunks]).block_until_ready(); ts = []
    for _ in range(5): a = time.time(); Y = jnp.concatenate([part3(d, ci, ri, nr, X3d) for d, ci, ri, nr in chunks]).block_until_ready(); ts.append(time.time() - a)
    R['gpu_segsum_matmat_3col_sec'] = ts; log(f'GPU segment_sum K@X(3) {ts}')
except Exception as e: R['gpu_segsum_3col_error'] = repr(e)[:300]
dump()
try:
    from jax.experimental import sparse as jsp
    del chunks, X3d; import gc; gc.collect()
    t = time.time(); cols = jnp.asarray(K.indices); rows = jnp.repeat(jnp.arange(D, dtype=jnp.int32), jnp.asarray(np.diff(ip)), total_repeat_length=K.nnz)
    Kb = jsp.BCOO((jnp.asarray(K.data), jnp.stack([rows, cols], 1)), shape=(D, D), indices_sorted=True, unique_indices=True); del rows, cols; Kb.data.block_until_ready(); R['bcoo_build_sec'] = time.time() - t
    f = jax.jit(lambda m, v: m @ v); y = f(Kb, xd).block_until_ready(); ts = []
    for _ in range(10): a = time.time(); y = f(Kb, xd).block_until_ready(); ts.append(time.time() - a)
    R['gpu_bcoo_matvec_sec'] = ts; R['gpu_bcoo_relerr'] = float(np.abs(np.asarray(y) - ycpu).max() / np.abs(ycpu).max()); log(f'GPU BCOO(cuSPARSE) K@x {ts} relerr {R["gpu_bcoo_relerr"]:.2e}')
except Exception as e: R['gpu_bcoo_error'] = repr(e)[:400]; log(f'BCOO failed {e!r}'[:300])
R['gpu_peak_GB'] = jax.devices()[0].memory_stats().get('peak_bytes_in_use', 0) / 1e9; R['status'] = 'DONE'; dump(); log('DONE')
os._exit(0)
