"""gate_il6.py RUNDIR: PASS if results.json carries known1 (passed), known2 (rel err < 1e-6 both directions), it1, it2, gate and the three passes' |c|."""
import sys, json
r = json.load(open(sys.argv[1] + '/results.json')); bad = []
for k in ('known1', 'known2', 'it1', 'it2', 'gate'):
    if k not in r: bad.append('missing ' + k)
if not bad:
    if not r['known1']['passed']: bad.append('known1 violation ' + str(r['known1']['violations']))
    if max(x['rel_err'] for x in r['known2']['rows']) > 1e-6: bad.append('known2 rel err ' + str([x['rel_err'] for x in r['known2']['rows']]))
    if 'c_norm2' not in r['it2']: bad.append('no pass after it2')
print('GATE FAIL: ' + '; '.join(bad) if bad else f"GATE PASS known1 passed, known2 rel err {[x['rel_err'] for x in r['known2']['rows']]}, gate move over start {r['gate']['E_FN_it2_minus_it1_over_start']:.3e}, exceeds={r['gate']['exceeds']}, core_h {r.get('core_h_total')}")
sys.exit(1 if bad else 0)
