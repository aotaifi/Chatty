#!/usr/bin/env python3
"""k5_gate_known.py RUN: KNOWN CASE gate.  RUN/grade/k4eq/ST_0 (K5 kernel with b1 = b2 = alpha_4) vs the K4 chain k4/grade/t/ST_0 block by block (same X0, seed, walker code): max |dE_mix|/site over the common blocks."""
import sys, json, numpy as np
R = sys.argv[1]; Q = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k4/grade/t/ST_0/blocks.jsonl'
rd = lambda p: np.array([json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')])
a = rd(R + '/grade/k4eq/ST_0/blocks.jsonl'); b = rd(Q); n = min(len(a), len(b)); d = np.abs(a[:n] - b[:n])
print(f'K5 kernel (chi = K4) vs K4 chain ST_0: {n} blocks (first 30 burn), max |dE|/site {d.max():.3e}, post-burn max {d[30:].max() if n > 30 else float("nan"):.3e}, mean {d.mean():.3e}; E/site K5 {a[30:n].mean():.9f} K4 {b[30:n].mean():.9f}')
print('GATE_OK' if n >= 120 and d.max() <= 1e-12 else 'GATE_FAIL')
