#!/usr/bin/env python3
"""k5_bench.py OUT.json : Phase A timings and sanity on the device: (i) t-mode parts for 256 pool walkers (ms/walker), p0-mode, (ii) chi_rows forward, chi_rows_grad (ms/row), (iii) E_L of psi_3 on pool rows (decode check)."""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import k5lib as K5, jax
R0 = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/'; D = '/scratch/a/A.Otaifi/wsloop_8x8_data/r4fit/'
f = np.array(np.load(R0 + 'k4/inputs/psi3_params.npz')['f'], float); f = .5 * (f + f.T) * (1 - np.eye(64))
w = np.load(D + 'rnd_r4_c0.npz')['rows'][::128][:256]; X = (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64)) * 2 - 1
print('device', jax.devices()[0], 'Sz', X.sum(1)[:5]); out = {}
al, E4 = -0.184232170203215, -31.92169
for mode in ('p0', 't'):
    g = K5.K5Guide(f, 8, 'full', al, al, 0.7 * E4, 0.3 * E4, mode=mode, wchunk=64, gc=8); g.parts(X[:64]); t = time.perf_counter(); P = g.parts(X); dt = time.perf_counter() - t
    out[f'{mode}_ms_per_walker'] = 1e3 * dt / len(X); print(mode, 'ms/walker', out[f'{mode}_ms_per_walker'], flush=True)
    if mode == 't': EL = (P['H1'] + P['H2']) / P['psi']; out['EL_mean'] = float(EL.mean()); out['EL_var'] = float(EL.var()); print('E_L', EL.mean(), EL.var(), 'H1/H2 means', (P['H1'] / P['psi']).mean(), (P['H2'] / P['psi']).mean(), flush=True)
lat = g.lat; M = P['m']
for ch in (16, 8):
    try:
        K5.chi_rows(lat, f, X[:64], M[:64], al, al, 0.7 * E4, 0.3 * E4, chunk=64); t = time.perf_counter(); K5.chi_rows(lat, f, X, M, al, al, 0.7 * E4, 0.3 * E4, chunk=64); dt = time.perf_counter() - t
        out['chi_fwd_ms_per_row'] = 1e3 * dt / len(X)
        for i, v, J in K5.chi_rows_grad(lat, f, X[:ch], M[:ch], al, al, 0.7 * E4, 0.3 * E4, chunk=ch): jax.block_until_ready(J)
        t = time.perf_counter()
        for i, v, J in K5.chi_rows_grad(lat, f, X[:128], M[:128], al, al, 0.7 * E4, 0.3 * E4, chunk=ch): jax.block_until_ready(J)
        out[f'chi_grad_ms_per_row_chunk{ch}'] = 1e3 * (time.perf_counter() - t) / 128; print(out, flush=True); break
    except Exception as e: print('chunk', ch, 'failed', repr(e)[:300]); out[f'chunk{ch}_fail'] = repr(e)[:200]
try: out['mem'] = jax.devices()[0].memory_stats()
except Exception: pass
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
