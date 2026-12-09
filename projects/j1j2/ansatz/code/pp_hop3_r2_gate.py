#!/usr/bin/env python3
"""pp_hop3_r2_gate.py ARMDIR [NCHAINS=8]: GUIDE_STATS gate of one round-2 arm (ARMDIR/c<j>/progress.txt): every chain has a GUIDE_STATS line with misses 0 and cap1_overflow_chunks 0,
and its result.json exists.  Prints 'GUIDE_STATS_GATE PASS|FAIL: ...' and per-chain numbers; exit 0 always (the verdict is the line)."""
import sys, json, re, os
R = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 8; bad = []; rows = []
for j in range(n):
    p = f'{R}/c{j}/progress.txt'
    if not os.path.exists(p): bad.append(f'c{j}: no progress.txt'); continue
    ls = [l for l in open(p) if 'GUIDE_STATS' in l]
    if not ls: bad.append(f'c{j}: no GUIDE_STATS line'); continue
    g = json.loads(ls[-1].split('GUIDE_STATS', 1)[1]); rows.append((j, g['misses'], g['cap1_overflow_chunks'], g['n_rows'], g['min_abs_gx']))
    if g['misses'] != 0 or g['cap1_overflow_chunks'] != 0: bad.append(f'c{j}: misses {g["misses"]} overflow chunks {g["cap1_overflow_chunks"]}')
    if not os.path.exists(f'{R}/c{j}/result.json'): bad.append(f'c{j}: no result.json')
print(f'GUIDE_STATS_GATE {"PASS" if not bad and len(rows) == n else "FAIL"}: {len(rows)}/{n} chains, ' + (' ; '.join(bad) if bad else 'misses 0, overflow chunks 0 on all'))
for r in rows: print(f'  c{r[0]}: misses {r[1]} overflow_chunks {r[2]} rows {r[3]} min|G| {r[4]:.3g}')
