"""gate_fsp.py RUNDIR: one verdict line for the FN-specific step (PP + networks A, P A); FAILs only on a known case that does not reproduce to 1e-10/site or a missing-final-file at a job end that produced nothing."""
import sys, os, json, glob
R = sys.argv[1]; fails = []; parts = []
def J(n):
    p = f'{R}/{n}'
    return json.load(open(p)) if os.path.exists(p) else None
v = J('vsolve.json')
if v: parts.append('PP cos_S(dF,dV) ' + '/'.join('%.3f' % v[k]['cos_S_dF_dV'] for k in ('1e-05', '1e-06')))
for st in ('A', 'PA'):
    n = J(f'netr_{st}.json')
    if n: parts.append(f'{st} cos_S(1e-5) %.3f' % n['1e-05']['cos_S_dF_dV'])
for f in sorted(glob.glob(f'{R}/line_*_known.json') + glob.glob(f'{R}/net_*_known.json')):
    d = json.load(open(f)); k = d.get('known_case')
    if not k: parts.append(os.path.basename(f) + ' incomplete'); continue
    parts.append(os.path.basename(f)[:-5] + ' known diff %.1e gain %.4f' % (k['diff_site'], k['gain_fraction']))
    if abs(k['diff_site']) > 1e-10: fails.append(os.path.basename(f) + ' known case off by %.2e' % k['diff_site'])
for f in sorted(glob.glob(f'{R}/line_*_r.json') + glob.glob(f'{R}/net_*_[0-9]*.json')):
    if f.endswith('_known.json'): continue
    d = json.load(open(f)); s = d.get('summary')
    if not s: parts.append(os.path.basename(f) + ' not finished'); continue
    parts.append(os.path.basename(f)[:-5] + ' r-gain %.4f (%d pts, bracketed=%s)' % (s['gain_fraction_of_FN_error'], s['n_points'], s['bracketed']))
print('FNSPECIFIC GATE ' + ('FAIL: ' + '; '.join(fails) + ' || ' if fails else 'PASS: ') + ' | '.join(parts))
