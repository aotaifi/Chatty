"""k4_refs.py RUN: a0 known case (post-burn 90 blocks of chains 0,1 vs psi_3 same window and block-by-block vs r4/psi3_arm) and brk blocks 5-23 vs psi_3 (reproduces the numbers in ANALYSIS.md)."""
import json, sys, numpy as np
R = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/'; K = 0.4989409
ld = lambda p: np.array([json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')])
for j in (0, 1):
    a = ld(R + f'k4/grade/a0/ST_{j}/blocks.jsonl'); b = ld(R + f'r4/psi3_arm/ST_{j}/blocks.jsonl')[:len(a)]; print('a0 chain', j, len(a), 'max|dE| vs psi3_arm same chain', np.abs(a - b).max())
A = np.array([ld(R + f'k4/grade/a0/ST_{j}/blocks.jsonl')[30:120].mean() for j in (0, 1)]); P = np.array([ld(R + f'r4/psi3_arm/ST_{j}/blocks.jsonl')[30:120].mean() for j in range(12)])
print('a0 90 post-burn blocks mean', A.mean(), 'psi_3 same window (12 chains)', P.mean(), '+-', P.std(ddof=1) / np.sqrt(12), 'chain std', P.std(ddof=1), 'a0-psi3 rel', (A.mean() - P.mean()) / K)
