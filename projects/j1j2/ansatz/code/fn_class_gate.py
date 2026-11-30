#!/usr/bin/env python3
"""fn_class_gate.py check|arms|arm3 : gate of the COPY-CLASS FLOOR jobs. Reads /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_floor/{check,arms,arm3}.json; prints GATE PASS/FAIL lines, exit 0 iff pass.
Lead's design (STORAGE 'ASTRA REVIEW'): arms 2 and 4 are COMPARATORS, not gates. Gates: (i) HF gradient vs FD on 3 random directions per objective <= 1e-4 rel, (ii) span control (target in the span -> zero loss, arms 1 and 2),
(iii) deliberately wrong gradient (sign of the first violated-bond term flipped) must FAIL (i), plus the arm-1/arm-0 known case.
check: reproduction <= 1e-8; chi_1 alpha0 (cold) and alpha* (warm) energies within 1e-6 rel of the stored grader values; FD HF-vs-FD rel <= 1e-4 for 4 (alpha, direction) cases; broken (alpha-0 formula on the alpha != 0 objective) FAILS.
arms : arm0 (w_fit0) N within 1e-6 rel of 0.8201789606e-6; T_1 grade within 1e-6 rel of 0.5942835229e-6; arm1 N within TOL=0.02e-6 of arm0 (refit tolerance: the LS head differs from Adam's only through its
       own weighted MSE gap; accepted if |dN| <= 0.02e-6 = 9% of L=0.226e-6, a lead decision); span control pass. (arm 4 is a comparator: printed, not gated.)
arm3 : status DONE; final N <= arm1 N + 1e-9 (the optimiser must not end above its start); prints R = (N - 0.5943e-6)/0.226e-6 (not gated)."""
import sys, json
D = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_floor'; m = sys.argv[1]; ok = True
def chk(name, cond, info=''):
    global ok; ok &= bool(cond); print(f'GATE {"PASS" if cond else "FAIL"} {name} {info}')
if m == 'check':
    c = json.load(open(f'{D}/check.json')); chk('status', c.get('status') == 'DONE')
    chk('reproduction', c['reproduction_max_abs'] <= 1e-8, c['reproduction_max_abs'])
    chk('chi1_alpha0_cold', abs(c['chi1_alpha0_cold']['rel']) <= 1e-6, c['chi1_alpha0_cold']['rel']); chk('chi1_alpha_star_warm', abs(c['chi1_alpha_star_warm']['rel']) <= 1e-6, c['chi1_alpha_star_warm']['rel'])
    chk('fd_3_directions_each', len(c.get('fd', [])) >= 6, len(c.get('fd', []))); chk('fd_pass', c.get('fd_pass'), [round(x['rel'], 10) for x in c.get('fd', [])])
    chk('wrong_sign_fails', c.get('fd_wrong_sign_fails'), [round(x['wrong_sign_rel'], 4) for x in c.get('fd', [])]); chk('alpha0_formula_on_alpha_objective_fails', c.get('fd_broken_fails'))
elif m == 'arms':
    a = json.load(open(f'{D}/arms.json')); A = a['arms']; chk('status', a.get('status') == 'DONE')
    chk('arm0_known', abs(A['arm0_wfit0']['known_rel']) <= 1e-6, A['arm0_wfit0']['known_rel']); chk('T1_known', abs(a['T1_known']['known_rel']) <= 1e-6, a['T1_known']['known_rel'])
    d = A['arm1_mse']['N'] - A['arm0_wfit0']['N']; chk('arm1_refit_tolerance', abs(d) <= 0.02e-6, f'dN {d:.3e}')
    chk('span_control', a.get('span_control', {}).get('pass'), a.get('span_control'))
    print('SIGNED N (1e-6/site), L = N - 0.5943: ' + '; '.join(f'{k} N {v["N"]*1e6:+.4f} L {(v["N"]-5.942835229354337e-07)*1e6:+.4f}' for k, v in A.items()))
elif m == 'arm3':
    r = json.load(open(f'{D}/arm3.json')); c = json.load(open(f'{D}/check.json')); chk('check_fd_pass', c.get('fd_pass') and c.get('fd_wrong_sign_fails')); chk('arms_span_control', json.load(open(f'{D}/arms.json')).get('span_control', {}).get('pass'))
    chk('status', r.get('status') == 'DONE'); chk('not_above_start', r['final']['N'] <= r['N_arm1'] + 1e-9, f'final {r["final"]["N"]:.4e} start {r["N_arm1"]:.4e}')
    print(f'SIGNED: N_final {r["final"]["N"]*1e6:+.4f}e-6, L = N - 0.5943e-6 = {(r["final"]["N"]-5.942835229354337e-07)*1e6:+.4f}e-6; R = {r["R"]:+.3f}  N_final {r["final"]["N"]*1e6:.4f}e-6  (arm1 {r["N_arm1"]*1e6:.4f}e-6) evals {r["n_evals"]}')
sys.exit(0 if ok else 1)
