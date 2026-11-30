"""a40_audit_gate.py RUNDIR: gate for one a40_audit device job. Files written + known case (K-type E_L on 300 configs vs s0 f64 launcher path, bar 1e-8 rel for f64 settings; f32 settings are reported, never adopted)."""
import sys, json, os, glob
R = sys.argv[1]; need = ['env.json', 'rate_A.json', 'sweep_f64.json', 'sweep_f32.json', 'rate_B.json', 'chain/c0/prof.json'] + [f'setting_{t}.json' for t in ('s0_f64_launcher', 's1_f64_autotune_default', 's2_f64_highest', 's3_f32_tf32_default', 's4_f32_highest', 's5_f32_highest_autotune_default', 's6_f32_nv_tf32_override0', 's7_f32_high')]
miss = [f for f in need if not os.path.exists(os.path.join(R, f))]
if miss: print('A40_AUDIT GATE FAIL missing', miss); sys.exit(1)
out = []; ok = True
for f in sorted(glob.glob(R + '/setting_s[1-7]*.json')):
    d = json.load(open(f)); v = d['vs_ref']; t = d['tag']; f64 = d['dtype'] == 'f64'
    guard = d.get('broken_guard_detected_at_1e-8')
    if not guard: ok = False
    out.append(f"{t}: EL_rel_max {v['EL_rel_max']:.2e} {'PASS' if (f64 and v['EL_rel_max'] <= 1e-8) else ('FAIL' if f64 else 'f32 report only')}")
    if f64 and v['EL_rel_max'] > 1e-8: out[-1] += ' <-- f64 setting changes E_L'
print('A40_AUDIT known case (vs s0, broken-version guard ' + ('detected' if ok else 'NOT detected') + '): ' + '; '.join(out))
print('A40_AUDIT GATE ' + ('PASS files written' if ok else 'FAIL broken guard'))
sys.exit(0 if ok else 1)
