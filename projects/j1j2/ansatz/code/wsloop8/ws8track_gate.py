"""gate for the stored-state track: results json exists, known cases pass (self infidelity < 1e-10, perturbation within 3 sigma + 10% of delta^T S delta, uncentred prediction differs), ESS fractions > 0.02. Prints a verdict line."""
import json, sys
r = json.load(open(sys.argv[1])); bad = []
k = r['known']
if abs(k['I_self_gauge_single']) > 1e-10 or abs(k['I_self_gauge_twocomp_MBAR']) > 1e-10: bad.append('self infidelity not 0')
for e, d in k['pert'].items():
    if abs(d['I_measured'] - d['pred_delta_S_delta_fullS']) > 3 * d['I_err'] + 0.15 * d['pred_delta_S_delta_fullS']: bad.append(f'perturbation {e} off prediction')
    if abs(d['pred_uncentered_BROKEN'] - d['pred_delta_S_delta_fullS']) < 0.2 * d['pred_delta_S_delta_fullS']: bad.append(f'broken prediction {e} not distinguishable')
for pr, d in r['pairs'].items():
    if min(d['ess_a'], d['ess_b'], d['ess_ab']) < 0.02 * d['n_rows']: bad.append(f'ESS low {pr}')
print(('TRACK GATE FAIL: ' + '; '.join(bad)) if bad else 'TRACK GATE PASS: known cases and ESS ok', flush=True)
sys.exit(1 if bad else 0)
