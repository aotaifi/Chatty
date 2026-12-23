"""gate for il_cand6A.py (run in the run directory): known case (S_E per bond = Gram to 1e-8, zeta/eta = special_pieces.json) and the design's numbers."""
import json, sys
r = json.load(open('resultsA.json')); u = r['predictions']['unit']; ka = r['known_A']; kz = r['known_special']
ok = ka['PASS_1e-8'] and kz['PASS_1e-8']
print('CAND6A GATE', 'PASS' if ok else 'FAIL', 'known_A', ka['S_E_raw_max_rel'], ka['S_E_perp_max_rel'], 'known_special', kz['PASS_1e-8'],
      'P1', u['P1_share_abs_m_le_0p25'], 'P2', u['P2_held'], 'P3', u['P3_share_lo_within_10pct'], 'KILL', u['KILL_ratio_max'], 'FIRED' if u['KILL_fired'] else 'not-fired',
      'broken_median_dm_top', u['broken_median_abs_dm_top']); sys.exit(0 if ok else 1)
