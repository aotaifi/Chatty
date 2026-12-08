"""pp_hop3_probe_gate.py RUN: gate of the two-hop guide rate probe.  PASS = >= 10 blocks (or MAXSEC with >= 3), GUIDE_STATS misses 0, all energies finite.
Prints s/block (median of blocks 2.., first block incl. compile), rows/block and s per 1000 rows."""
import json, re, sys, os, numpy as np
run = sys.argv[1]; p = os.path.join(run, 'Q2_0', 'progress.txt'); L = open(p).read().splitlines() if os.path.exists(p) else []
bl = [l for l in L if re.search(r'PROGRESS block \d+/\d+', l)]
sec = np.array([float(re.search(r' sec ([0-9.]+)', l).group(1)) for l in bl]); rows = np.array([int(re.search(r' rows (\d+)', l).group(1)) for l in bl])
em = np.array([float(re.search(r'E_mix/N (\S+)', l).group(1)) for l in bl])
gs = [l for l in L if 'GUIDE_STATS' in l]; st = json.loads(gs[-1].split('GUIDE_STATS ', 1)[1]) if gs else {}
cost = [l for l in L if 'COST stage grade' in l]; maxs = any('MAXSEC' in l for l in L)
ok = (len(bl) >= 10 or (maxs and len(bl) >= 3)) and st.get('misses', 1) == 0 and np.all(np.isfinite(em))
ss = sec[1:] if len(sec) > 1 else sec
print(f"PROBE_GATE {'PASS' if ok else 'FAIL'} blocks {len(bl)} maxsec {maxs} s_per_block_median {np.median(ss) if len(ss) else float('nan'):.1f} first_block {sec[0] if len(sec) else float('nan'):.1f} "
      f"rows_per_block {np.mean(rows) if len(rows) else float('nan'):.0f} s_per_1000_rows {1000 * ss.sum() / max(1, rows[1:].sum() if len(rows) > 1 else rows.sum()):.1f} misses {st.get('misses')} n2max {st.get('n2max')} dA {st.get('dA_seen')} "
      f"E_mix/N mean {em.mean() if len(em) else float('nan'):.6f} | {cost[-1].split('PROGRESS ', 1)[1] if cost else 'no COST line'}")
sys.exit(0 if ok else 1)
