"""gate_fs.py RUNDIR: one verdict line for the FN-slope job."""
import sys, os, json
R = sys.argv[1]; fails = []; parts = []
def J(n):
    p = f'{R}/{n}'
    if not os.path.exists(p): fails.append(n + ' missing'); return None
    return json.load(open(p))
b = J('base.json')
if b:
    if not b.get('reproduced'): fails.append('start energies not reproduced')
    parts.append(f"E_var {b['E_var_site']:.6e} E_FN {b['E_FN_site']:.6e} (dev {b['dE_var']:.1e}/{b['dE_FN']:.1e})")
s = J('solve.json')
if s: parts.append('q_g(1e-5) %.3g' % s['ridge']['1e-05']['q_g'] + ' score_sym %.3g plain %.3g' % (s['ridge']['1e-05']['score_sym']['score'], s['ridge']['1e-05']['score_plain']['score']))
for r in ('1e-05', '0.0001', '1e-06'):
    l = J(f'line_{r}.json')
    if l:
        sm = l.get('summary')
        if not sm: fails.append(f'line_{r} not finished'); continue
        parts.append(f"line {r}: gain {sm['gain_fraction_of_FN_error']:.3g} of FN error, {sm['n_points']} pts, bracketed={sm['bracketed']}")
n = J('noise_1e-05.json')
if n:
    parts.append('SNR %.3g' % n['SNR'])
    if abs(n['g_dot_dhat_moments'] - n['g_dot_dhat_tables']) > 1e-5 * abs(n['g_dot_dhat_moments']): fails.append('g.d moments vs tables disagree')
e = f'{R}/noise_1e-05_ext.json'
if os.path.exists(e): parts.append('ext trunc SNR ' + str({k: round(v['SNR'], 6) for k, v in json.load(open(e))['truncation'].items()}))
print('FNSLOPE GATE ' + ('FAIL: ' + '; '.join(fails) + ' || ' if fails else 'PASS: ') + ' | '.join(parts))
