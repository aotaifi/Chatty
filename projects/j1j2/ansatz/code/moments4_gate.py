#!/usr/bin/env python3
"""moments4_gate.py RUNDIR: known cases (i)-(iii) and the broken arm of the moments4 check; prints the arm table. Does not decide pass/kill of the physics."""
import json, sys, os
R = sys.argv[1]; ok = []; msg = []
def J(f):
    p = f'{R}/{f}'; return json.load(open(p)) if os.path.exists(p) else None
if len(sys.argv) > 2 and sys.argv[2] == 'mom':
    mom = J('mom.json')
    if mom is None: print('MOMENTS4_MOM_GATE FAIL no mom.json'); sys.exit(0)
    c = [('(ii)', mom['check_ii_len4_maxrel'] < 1e-9 and mom['check_ii_broken_min_miss'] > 1e-3, f'length-4 max rel err {mom["check_ii_len4_maxrel"]:.2e} (16 words x 100 rows), length-3 {mom["check_ii_len3_maxrel"]:.2e}; broken min miss {mom["check_ii_broken_min_miss"]:.2e}'),
         ('(iii)', mom['check_iii_maxrel'] < 1e-9 and mom['identity_maxrel'] < 1e-9 and mom['check_iii_broken_maxrel'] > 1e-6, f'identity rel {mom["identity_maxrel"]:.2e}; mu_HH vs H applied twice rel {mom["check_iii_maxrel"]:.2e}; broken {mom["check_iii_broken_maxrel"]:.2e}'),
         ('11-19 moments', max(mom['old_moments_maxrel'].values()) < 1e-9, f'max rel diff {max(mom["old_moments_maxrel"].values()):.2e}'), ('r1*', mom['r1_known_max'] < 1e-8 and mom['r1_vs_old'] < 1e-8, f'vs lA_1 {mom["r1_known_max"]:.2e} (rows>1e-9: {mom["r1_known_rows_gt1e9"]}), vs 11-19 {mom["r1_vs_old"]:.2e}')]
    print(f'MOMENTS4_MOM_GATE {"PASS" if all(x[1] for x in c) else "FAIL"}: ' + ' | '.join(f'{x[0]} {"ok" if x[1] else "FAILED"}' for x in c))
    for x in c: print(x[0], x[2])
    print('cost:', [(d['op'], round(d['sec_wall'], 1)) for d in mom['cost']], 'single-thread s/matvec', round(mom['single_thread_sec_per_matvec']))
    sys.exit(0)
mom, fit = J('mom.json'), J('fit.json'); gr = {t: J(f'grade_{t}.json') for t in ('L2', 'L3', 'L4', 'L4p', 'broken_L4')}
def chk(name, cond, txt): ok.append(bool(cond)); msg.append(f'{name} {"ok" if cond else "FAILED"}: {txt}')
if mom is None or fit is None or gr['L2'] is None: print('MOMENTS4_GATE FAIL missing mom.json / fit.json / grade_L2.json'); sys.exit(0)
q2 = gr['L2']['q2']; cv = fit['fits']['L2']['eps2_cv']
chk('(i)', abs(q2 - 0.591) < 0.005 and abs(cv - 0.181) < 0.002, f'L2 q_2 {q2:.4f} (11-19: 0.5914), CV eps2 {cv:.5f} (11-19: 0.18060)')
chk('(ii)', mom['check_ii_len4_maxrel'] < 1e-9 and mom['check_ii_broken_min_miss'] > 1e-3, f'length-4 max rel err {mom["check_ii_len4_maxrel"]:.2e} over 16 words x 100 rows; broken min miss {mom["check_ii_broken_min_miss"]:.2e}')
chk('(iii)', mom['check_iii_maxrel'] < 1e-9 and mom['identity_maxrel'] < 1e-9 and mom['check_iii_broken_maxrel'] > 1e-6, f'identity mu_H rel {mom["identity_maxrel"]:.2e}; mu_HH from signed length-2 words rel {mom["check_iii_maxrel"]:.2e}; broken {mom["check_iii_broken_maxrel"]:.2e}')
b = gr['broken_L4']
if b is None: chk('broken', False, 'grade_broken_L4.json missing')
else: chk('broken', b['q2'] <= q2 + 0.03 and fit['fits']['broken_L4']['eps2_cv'] >= cv - 0.005, f'broken L4 q_2 {b["q2"]:.4f} CV {fit["fits"]["broken_L4"]["eps2_cv"]:.5f} vs L2 {q2:.4f} / {cv:.5f} (noise allowed: 0.03 in q_2, 0.005 in eps2)')
print(f'MOMENTS4_GATE {"PASS" if all(ok) else "FAIL"}: ' + ' | '.join(m.split(':')[0] for m in msg))
for m in msg: print(m)
for t in ('L2', 'L3', 'L4', 'L4p', 'broken_L4'):
    g = gr[t]; f = fit['fits'].get(t, {})
    print(f'ARM {t}: q_2 {g["q2"]:.4f} N {g["N"]:.4e} alpha {g["alpha"]} | CV eps2 {f.get("eps2_cv", float("nan")):.5f} in-sample {f.get("eps2_in", float("nan")):.5f} n_par {f.get("n_par")}' if g else f'ARM {t}: no grade')
print('shuffled-target L4p CV eps2', fit['fits'].get('shuffled_L4p', {}).get('eps2_cv'))
