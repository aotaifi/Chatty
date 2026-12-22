"""make_table4.py RUNDIR: table of the 4x4 imitation loop (RUNDIR/four, RUNDIR/four_long) -> RUNDIR/four/TABLE.md"""
import sys, json, os
R = sys.argv[1]; out = []
def L(p):
    return json.load(open(p)) if os.path.exists(p) else None
st = L(f'{R}/four/results_starts.json'); k = L(f'{R}/four/results_known.json'); br = L(f'{R}/four/results_broken.json'); G = L(f'{R}/four/results_G.json')
out.append('# 4x4 imitation loop (full pair product, 256 f params, A1-projected; E per site above exact)\n')
out.append(f"s1: {st['s1']}\n\ns2: {st['s2']}\n")
out.append('## KNOWN 1 (perfect storing) and KNOWN 2 (finite difference)\n')
for t, v in k['known'].items():
    out.append(f"{t}: known1 passed={v['known1']['passed']}; slack (Evar_next-EFN, EFN-Evar) per round: " + '; '.join(f"({s['Evar_next_minus_EFN']:.2e}, {s['EFN_minus_Evar']:.2e})" for s in v['known1']['slack']) + '\n')
    out.append(f"{t}: known2 rel err " + ', '.join(f"{x['dir']} eps {x['eps']:g}: {x['rel_err']:.2e}" for x in v['known2']) + f"; |c|={v['c_norm2']:.2e}\n")
out.append('## BROKEN (ARM F round 1, rho permuted within |psi|^2 decile), dE_FN / start FN error\n')
for t, v in br['broken'].items():
    out.append(f"{t}: true F round 1 {v['true_F_round1_dE_FN_over_start']:+.4f}; permuted: " + ', '.join(f"{o['dE_FN_over_start']:+.4f}" for o in v['perm']) + f"; min {v['min_dE']:+.4f}\n")
for tag, d in (('rounds<=40 (rest rule applied)', 'four'), ('long run (no early stop)', 'four_long')):
    for t in ('F_s1', 'F_s2', 'H_s1', 'H_s2'):
        r = L(f'{R}/{d}/results_{t}.json')
        if not r or 'arms' not in r or not r['arms']: continue
        a = list(r['arms'].values())[0]; rows = a['rows']
        out.append(f"\n## ARM {t} [{tag}]  start FN error {a['fn_start']:.4e}; first round with |dE_FN| < 0.1% of start: {a['rest_round']}\n\nround | E_var | E_FN | E_FN/start | dE_FN/start | overlap(state,phi) | |Cov(O,phi/psi)|\n---|---|---|---|---|---|---\n")
        sel = [x for x in rows if x['round'] in (0, 1, 2, 3, 5, 10, 20, 30, 40, 60, 100, 200, 400, 800) or x is rows[-1]]
        for x in sel: out.append(f"{x['round']} | {x['E_var_site']:.4e} | {x['E_FN_site']:.4e} | {x['E_FN_over_start']:.4f} | {x.get('dE_FN_over_start', float('nan')):.2e} | {x['ov_state_with_phi']:.10f} | {x['cov_phi_norm2']:.2e}\n")
if G:
    for t, v in G['arm_G'].items():
        out.append(f"\n## ARM G from {t}: start FN error {v['fn_start']:.3e}; step gain < 0.1% first at step {v['stop_step_gain_below_0p1pct']}; lowest E_FN {v['lowest_E_FN_site']:.4e} ({v['lowest_E_FN_over_start']:.3e} of start); E_FN at the stop-rule step {v['E_FN_at_stop_rule']}\n")
open(f'{R}/four/TABLE.md', 'w').write(''.join(out)); print(''.join(out)[:6000])
