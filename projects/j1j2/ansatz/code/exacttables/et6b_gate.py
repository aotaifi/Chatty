import json, sys
r = json.load(open('et6b_results.json')); ok = r['nsing'] == 0 and r['kdev'] < 1e-6 and r.get('crosscheck_T_block_rel_diff_vs_A', 1.0) < 1e-6 and r.get('crosscheck_r_norm_rel_diff_vs_A', 1.0) < 1e-6
print('ET6B GATE', 'PASS' if ok else 'FAIL', 'T-block vs A', r.get('crosscheck_T_block_rel_diff_vs_A'), 'shares@16/64/256 unrestricted', r['sets']['unrestricted']['share_at']); sys.exit(0 if ok else 1)
