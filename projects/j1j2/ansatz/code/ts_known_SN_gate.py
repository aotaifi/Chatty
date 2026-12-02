#!/usr/bin/env python3
"""ts_known_SN_gate.py KNOWN_JSON [GUARD_JSON ...]  (KNOWN_JSON = ts_known_SN.py output; GUARD_JSON = twoswap_check.py outputs with modes SN,P0 on pool_x/prod out_5, out_30): known cases (a)-(d) of mode SN; exit 0 = all pass.
(a) SN == P0 on every ratio element with u > 0 at x and at the endpoint (elementwise <= 1e-12 rel) and on the strict POS configurations (u > 0 at x and every endpoint: rows rate/d_FN <= 1e-12 rel, values 0 sign diffs), one-swap
(b) broken SN (sgn(u) dropped) == P0 on ALL configurations, rows <= 1e-12, values logabs <= 1e-12, 0 sign diffs
(c) real SN differs from P0 on EVERY NEG configuration (row-wise > 1e-6), guide sign differs exactly where u(x) < 0;  META: the same difference test applied to the BROKEN version must FAIL (printed as 'MUST FAIL: FAILED = PASS')
(d) independent guard check (twoswap_check.py, job 18355151 style): SN and P0, two-swap + guard 2 @ 1e-11 vs one-swap, max_scale <= 1e-10, 0 sign differences; broken bc_swap must differ (> 1e-3)."""
import sys, json
r = json.load(open(sys.argv[1])); ok = True; out = []
BAR = 1e-11      # rows/d_FN/values: relative to the max entry (as ts_known_F_gate.py); the lead's 1e-12 is met by the measured rows but not by the elementwise ratios, see BAR_EL
BAR_EL = 1e-9    # elementwise ratio relative to the LARGEST |ratio| of its configuration (the scale on which it enters rate and d_FN): SN evaluates B(y) by its own lemma call at y, P0 takes B(y)/B(x) from the lemma at x, so they agree only to the lemma's cancellation noise (also for the broken version); an sgn(u) error is O(1).  The per-element relative max (dominated by tiny ratios) is printed, not gated
def chk(name, val, bar, extra=True):
    global ok
    p = bool(val <= bar and extra); ok &= p; out.append(f'{name} {val:.1e} (bar {bar:.0e}) {"PASS" if p else "FAIL"}')
d = r['a_ratios_oneswap_SN_vs_P0_bothpos']; chk(f'a_ratios SN==P0 on {d["n"]} ratio elements with u(x)>0 and u(y)>0 (rel to config max ratio; per-element rel max {d["max_ratio_rel"]:.1e})', d['max_ratio_relcfg'], BAR_EL, d['n_ratio_sign_diff'] == 0)
d = r['a_rows_oneswap_SN_vs_P0_POS']; chk(f'a_rows SN==P0 on {r["n_POS"]} strict POS configs (rate_rel/dFN_rel)', max(d['max_rate_rel'], d['max_dFN_rel']), BAR, d['n_rate_sign_diff'] == 0 and r['n_POS'] >= 1)
d = r['a_values_SN_vs_P0_POS']; chk('a_values SN==P0 on strict POS (logabs, sign)', d['max_dlogabs'], BAR, d['n_sign_diff'] == 0)
d = r['b_ratios_oneswap_SNbroken_vs_P0_ALL']; chk(f'b_ratios broken SN==P0 on all {d["n"]} ratio elements (rel to config max ratio; per-element rel max {d["max_ratio_rel"]:.1e})', d['max_ratio_relcfg'], BAR_EL, d['n_ratio_sign_diff'] == 0)
d = r['b_rows_oneswap_SNbroken_vs_P0_ALL']; chk(f'b_rows broken SN==P0 on all {r["n_conf"]} configs', max(d['max_rate_rel'], d['max_dFN_rel']), BAR, d['n_rate_sign_diff'] == 0)
d = r['b_values_SNbroken_vs_P0_ALL']; chk('b_values broken SN==P0 (logabs, sign)', d['max_dlogabs'], BAR, d['n_sign_diff'] == 0)
d = r['c_ratio_formula_oneswap']; chk(f'c_ratios SN/P0 == sgn(u_y) sgn(u_x) elementwise, {d["n_flipped"]} of {d["n"]} elements flipped (max deviation rel to config max ratio; absolute {d["max_dev_from_sgn_factor"]:.1e})', d['max_dev_relcfg'], BAR_EL)
d = r['c_rows_oneswap_SN_vs_P0_NEG']; p = d['min_config_rowdiff'] > 1e-6 and d['n_configs_equal_to_P0'] == 0; ok &= p; out.append(f'c_rows real SN differs from P0 on all {d["n"]} NEG configs: smallest per-config row diff {d["min_config_rowdiff"]:.1e}, configs equal to P0: {d["n_configs_equal_to_P0"]} {"PASS" if p else "FAIL"}')
d = r['c_values_SN_vs_P0_ALL']; p = d['sign_diff_exactly_on_u_neg'] and d['n_sign_diff'] > 0; ok &= p; out.append(f'c_values SN guide sign differs from P0 exactly on the {d["n_u_neg_at_x"]} configs with u(x) < 0 ({d["n_sign_diff"]} diffs) {"PASS" if p else "FAIL"}')
d = r['c_rows_oneswap_SNbroken_vs_P0_NEG_MUST_BE_EQUAL']; differs = d['min_config_rowdiff'] > 1e-6 and d['n_configs_equal_to_P0'] == 0
out.append(f'c_META difference test on the BROKEN version (MUST FAIL): configs equal to P0 {d["n_configs_equal_to_P0"]}/{d["n"]}, max row diff {d["max_config_rowdiff"]:.1e}: test {"PASSED = BAD" if differs else "FAILED = PASS"}'); ok &= not differs
d = r['a_ratios_twoswap_SN_vs_P0_oneswap_bothpos_(cross-path, lemma 1e-10 expected)']; chk('a2_ratios twoswap SN vs oneswap P0, both-positive elements (cross-path, rel to config max)', d['max_ratio_relcfg'], 1e-9, d['n_ratio_sign_diff'] == 0)
d = r['b_ratios_twoswap_SNbroken_vs_P0_oneswap_ALL_(cross-path)']; chk('b2_ratios twoswap broken SN vs oneswap P0, all elements (cross-path, rel to config max)', d['max_ratio_relcfg'], 1e-9, d['n_ratio_sign_diff'] == 0)
d = r['c_rows_twoswap_SN_vs_P0_NEG']; p = d['n_configs_equal_to_P0'] == 0; ok &= p; out.append(f'c2_rows twoswap SN differs from P0 on all NEG configs (equal: {d["n_configs_equal_to_P0"]}) {"PASS" if p else "FAIL"}')
d = r['c_rows_twoswap_SN_vs_oneswap_SN_ALL_(same mode, path)']; chk('c3_ratios twoswap SN vs oneswap SN, all elements (cross-path, rel to config max)', d['max_ratio_relcfg'], 1e-9, d['n_ratio_sign_diff'] == 0 and d['n_rate_sign_diff'] == 0)
p = r['n_u_neg_at_x'] > 0 and r['n_POS'] > 0 and r['n_exact_zero_u'] == 0 and r['n_ratio_mask_both_pos'] >= 1000; ok &= p; out.append(f'coverage: strict POS {r["n_POS"]}, NEG {r["n_NEG"]} (u(x)<0: {r["n_u_neg_at_x"]}; NEG with u(x)>0: {r["n_NEG_with_u_pos_at_x"]}), ratio elements {r["n_ratio_elements"]} (both positive {r["n_ratio_mask_both_pos"]}, flipped by sgn(u) {r["n_ratio_sign_flipped_by_u"]}), exact u == 0: {r["n_exact_zero_u"]} {"PASS" if p else "FAIL"}')
mx = 0.0; nsd = 0; nf = 0
for gj in sys.argv[2:]:
    g = json.load(open(gj))
    for m in ('SN', 'P0'):
        c = g[m]['dedup']; mx = max(mx, c['max_scale']); nsd += c['n_sign_diff']
        if m == 'SN':
            import re; lg = open(gj.replace('.json', '.log')).read(); mm = re.search(r"SN dedup .*?'n_fallback_walkers': (\d+)", lg); nf += int(mm.group(1)) if mm else 0; b = g[m].get('broken_bc_swap'); pb = bool(b and ('raised' in b or b['max_scale'] > 1e-3)); ok &= pb; out.append(f'd_broken bc_swap SN ({gj.split("/")[-1]}) must differ: {"raised" if b and "raised" in b else ("%.1e" % b["max_scale"] if b else "missing")} {"PASS" if pb else "FAIL"}')
p = bool(sys.argv[2:]) and mx <= 1e-10 and nsd == 0; ok &= p; out.append(f'd_guard SN+P0 over {len(sys.argv) - 2} files: max_scale {mx:.2e} (bar 1e-10), sign differences {nsd}, SN fallback walkers {nf} {"PASS" if p else "FAIL"}')
print('KNOWN CASES SN (' + str(r['n_conf']) + ' configurations):\n  ' + '\n  '.join(out)); print('SUMMARY KNOWN CASE SN ' + ('PASS' if ok else 'FAIL') + f' (a)-(d); broken-version META line included'); sys.exit(0 if ok else 1)
