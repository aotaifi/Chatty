"""refine_cost_gate.py OUT: gate of refine_cost.py.  Prints the known case, the ratios and 'REFINE_COST_GATE <verdict>':
  INVALID   known case failed (true > 1e-10 or a broken version within 1e-6), or < 256 walkers timed in the refined step, or no K blocks;
  AFFORDABLE / NOT AFFORDABLE  refined H100 s/block (measured ratio x measured K rate 5.0) <= 15 / > 15 (docs/designs/2026-12-07_D3_equal_cost_8x8.md s.3)."""
import json, sys, os
r = json.load(open(os.path.join(sys.argv[1], 'result.json'))); k = r['known']; q = r.get('ratio', {})
print(f"device: {r['device']}")
print(f"KNOWN rows {k['rows']}: true {k['T_true']:.2e} (S1 mode {k['S1_true']:.2e}; x rows vs walker batch {k['T_x_rows_vs_walker_batch']:.2e}); broken alpha x1.01 {k['T_broken_alpha101']:.2e}, wrong hop {k['T_broken_wrong_hop']:.2e} -> {'PASS' if k['pass'] else 'FAIL'}")
for nm, b in r.get('blocks', {}).items(): print(f"blocks {nm}: s/block {b['sec_med']:.2f} rows/block {b['rows_med']:.0f}")
for nm in ('ref_S1', 'ref_T'):
    if nm in r: print(f"{nm}: {r[nm]['walkers_complete']}/{r[nm]['walkers']} walkers, {r[nm]['sec_per_walker']:.3f} s per walker step, capped {r[nm]['capped']}")
for kk, v in q.items(): print(f"{kk}: {v}")
ok = k['pass'] and r.get('ref_T', {}).get('walkers_complete', 0) >= 256 and 'ratio_block' in q
if not ok: print('REFINE_COST_GATE INVALID'); sys.exit(0)
h = q['H100_s_per_block']
print(f"REFINE_COST_GATE {'AFFORDABLE' if h <= 15 else 'NOT AFFORDABLE'} refined {h:.1f} H100 s/block = measured ratio {q['ratio_block']:.2f} x measured K rate 5.0 (per-walker ratio at batch 256: {q['ratio_per_walker_batch256']:.2f})")
