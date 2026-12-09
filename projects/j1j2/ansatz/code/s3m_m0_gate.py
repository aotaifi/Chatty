#!/usr/bin/env python3
"""s3m_m0_gate.py CONSTSDIR [--selftest]: gate of the E_L[M0] pass + consts (s3m_m0_consts.py output; bad-sign start step 1).
Lines: merge.json without 'fail'; rows n == 519124 (--n); recheck E_L and nbEL max_rel <= 1e-9 with >= 300 / >= 100 rows; max elchk <= 2e-9; consts.json alpha, E, E1_ritz finite, w == [1, 0];
check_h2 (Hermiticity <h1'^2>/<vt h2'>) within 3 sigma (jackknife) + 0.01 of 1; the two chain halves agree: |E_s1 - E_s2| and |alpha_s1 - alpha_s2| <= 3 sqrt(err1^2 + err2^2);
observables.json present with finite D0, D1, w_Fns, w_FL.  Prints one line per check and 'S3M_M0_GATE PASS|FAIL'.  --selftest: broken copies (alpha of half 2 shifted by 10 sigma, a NaN E, a failed merge,
check_h2 = 1.2) must each FAIL; prints 'S3M_M0_GATE SELFTEST PASS|FAIL'."""
import os, sys, json, copy, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--n', type=int, default=519124); ap.add_argument('--min_el', type=int, default=300); ap.add_argument('--min_nb', type=int, default=100)
a = ap.parse_args()


def load(d):
    J = lambda f: json.load(open(os.path.join(d, f)))
    return dict(merge=J('merge.json'), consts=J('consts.json'), s1=J('vmc_s1.json'), s2=J('vmc_s2.json'), obs=J('observables.json') if os.path.exists(os.path.join(d, 'observables.json')) else None)


def gate(X, n_exp, verbose=True):
    out = []; m = X['merge']; c = X['consts']
    def ck(name, ok, info=''): out.append(bool(ok)); verbose and print(f'{"PASS" if ok else "FAIL"} {name} {info}')
    ck('merge ok', 'fail' not in m, m.get('fail', ''))
    if 'fail' in m: return False
    ck('rows', m['n'] == n_exp, f"{m['n']} vs {n_exp}")
    ck('recheck E_L', m['recheck_EL_max_rel'] <= 1e-9 and m['recheck_EL_rows'] >= a.min_el, f"{m['recheck_EL_max_rel']:.2e} on {m['recheck_EL_rows']} rows")
    ck('recheck nbEL', m['recheck_nbEL_max_rel'] <= 1e-9 and m['recheck_nbEL_rows'] >= a.min_nb, f"{m['recheck_nbEL_max_rel']:.2e} on {m['recheck_nbEL_rows']} rows")
    ck('elchk', m['max_elchk'] <= 2e-9,  # 12-09 amp lead: 1 of 519,124 rows at 1.13e-9, median 7e-15
        f"{m['max_elchk']:.2e}")
    ck('consts finite, w = 1', all(np.isfinite(c[k]) for k in ('alpha', 'E', 'E1_ritz', 'alpha_err', 'E_err')) and list(c['w']) == [1.0, 0.0], f"alpha {c['alpha']} E {c['E']}")
    h = c['check_h2']; ck('check_h2', abs(h['s2_over_s2b'] - 1) <= 3 * h['err'] + 0.01, f"{h['s2_over_s2b']:.4f} +- {h['err']:.4f}")
    for k in ('E', 'alpha'):
        d = abs(X['s1'][k]['value'] - X['s2'][k]['value']); e = np.hypot(X['s1'][k]['err'], X['s2'][k]['err']); ck(f'halves agree {k}', np.isfinite(d) and d <= 3 * e, f'|diff| {d:.3e} vs 3 sigma {3 * e:.3e}')
    o = X['obs']; ck('observables', o is not None and all(np.isfinite(o[k]['value']) for k in ('D0', 'D1', 'w_Fns', 'w_FL')))
    return all(out)


X = load(a.d)
if not a.selftest:
    ok = gate(X, a.n); print(f'S3M_M0_GATE {"PASS" if ok else "FAIL"} {a.d}'); sys.exit(0 if ok else 1)
base = gate(X, a.n, verbose=False); res = [('unbroken passes', base)]
B = copy.deepcopy(X); B['s2']['alpha']['value'] += 10 * np.hypot(B['s1']['alpha']['err'], B['s2']['alpha']['err']); res.append(('alpha half shifted 10 sigma fails', not gate(B, a.n, False)))
B = copy.deepcopy(X); B['consts']['E'] = float('nan'); res.append(('NaN E fails', not gate(B, a.n, False)))
B = copy.deepcopy(X); B['merge'] = dict(fail='x'); res.append(('failed merge fails', not gate(B, a.n, False)))
B = copy.deepcopy(X); B['consts']['check_h2'] = dict(s2_over_s2b=1.2, err=0.001); res.append(('check_h2 1.2 fails', not gate(B, a.n, False)))
for nm, ok in res: print(f'{"PASS" if ok else "FAIL"} selftest: {nm}')
ok = all(r[1] for r in res); print(f'S3M_M0_GATE SELFTEST {"PASS" if ok else "FAIL"}'); sys.exit(0 if ok else 1)
