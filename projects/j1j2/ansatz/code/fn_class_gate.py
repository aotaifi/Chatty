#!/usr/bin/env python3
"""fn_class_gate.py check|arms|arm3 : gate of the COPY-CLASS FLOOR jobs. Reads /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_floor/{check,arms,arm3}.json; prints GATE PASS/FAIL lines, exit 0 iff pass.
check: reproduction <= 1e-8; chi_1 alpha0 (cold) and alpha* (warm) energies within 1e-6 rel of the stored grader values; FD HF-vs-FD rel <= 1e-4 for 4 (alpha, direction) cases; broken (alpha-0 formula on the alpha != 0 objective) FAILS.
arms : arm0 (w_fit0) N within 1e-6 rel of 0.8201789606e-6; T_1 grade within 1e-6 rel of 0.5942835229e-6; arm1 N within TOL=0.02e-6 of arm0 (refit tolerance: the LS head differs from Adam's only through its
       own weighted MSE gap; accepted if |dN| <= 0.02e-6 = 9% of L=0.226e-6, a lead decision); broken arm4 N >= arm1 N - 1e-9 (must not lower N).
arm3 : status DONE; final N <= arm1 N + 1e-9 (the optimiser must not end above its start); prints R = (N - 0.5943e-6)/0.226e-6 (not gated)."""
import sys, json
D = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_floor'; m = sys.argv[1]; ok = True
def chk(name, cond, info=''):
    global ok; ok &= bool(cond); print(f'GATE {"PASS" if cond else "FAIL"} {name} {info}')
if m == 'check':
    c = json.load(open(f'{D}/check.json')); chk('status', c.get('status') == 'DONE')
    chk('reproduction', c['reproduction_max_abs'] <= 1e-8, c['reproduction_max_abs'])
    chk('chi1_alpha0_cold', abs(c['chi1_alpha0_cold']['rel']) <= 1e-6, c['chi1_alpha0_cold']['rel']); chk('chi1_alpha_star_warm', abs(c['chi1_alpha_star_warm']['rel']) <= 1e-6, c['chi1_alpha_star_warm']['rel'])
    chk('fd_pass', c.get('fd_pass'), [round(x['rel'], 8) for x in c.get('fd', [])]); chk('fd_broken_fails', c.get('fd_broken_fails'), [round(x['broken_rel'], 4) for x in c.get('fd', [])])
elif m == 'arms':
    a = json.load(open(f'{D}/arms.json')); A = a['arms']; chk('status', a.get('status') == 'DONE')
    chk('arm0_known', abs(A['arm0_wfit0']['known_rel']) <= 1e-6, A['arm0_wfit0']['known_rel']); chk('T1_known', abs(a['T1_known']['known_rel']) <= 1e-6, a['T1_known']['known_rel'])
    d = A['arm1_mse']['N'] - A['arm0_wfit0']['N']; chk('arm1_refit_tolerance', abs(d) <= 0.02e-6, f'dN {d:.3e}')
    chk('arm4_broken_not_lower', A['arm4_broken_Knorm_kept']['N'] >= A['arm1_mse']['N'] - 1e-9, f'arm4 {A["arm4_broken_Knorm_kept"]["N"]:.4e} arm1 {A["arm1_mse"]["N"]:.4e}')
    print('N (1e-6/site): ' + ', '.join(f'{k} {v["N"]*1e6:.4f}' for k, v in A.items()))
elif m == 'arm3':
    r = json.load(open(f'{D}/arm3.json')); chk('status', r.get('status') == 'DONE'); chk('not_above_start', r['final']['N'] <= r['N_arm1'] + 1e-9, f'final {r["final"]["N"]:.4e} start {r["N_arm1"]:.4e}')
    print(f'R = {r["R"]:.3f}  N_final {r["final"]["N"]*1e6:.4f}e-6  (arm1 {r["N_arm1"]*1e6:.4f}e-6) evals {r["n_evals"]}')
sys.exit(0 if ok else 1)
