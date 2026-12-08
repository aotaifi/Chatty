#!/usr/bin/env python3
"""leff_gate.py DAT : gate of the L_eff audit (2026-12-07). Compares leff_grade.py's solves with the recorded values of the same
grader (round_map.py) on the same tables. PASS = every recorded value reproduced to rel 1e-6 AND every broken case
(alpha forced to 0 in K) differs from K by rel > 1e-2 (and equals the recorded alpha-0 FN energy, which is part of the first rule).
Prints one line 'LEFF_GATE PASS|FAIL ...' plus the new value E_FN(A_0) under s2 (no record exists)."""
import sys, json
DAT = sys.argv[1]
# (file, tag, alpha, recorded value, source of the record)
REF = [
 ('SR1', 'X1', '0.0', 7.997661162464611e-07, 'cycle6_store/stage0.json round.N_T_alpha0 (job 18249111)'),
 ('SR1', 'X1', '-0.125334', 5.942835229354337e-07, 'cycle6_store/stage0.json round.N_T; = cycle5_r1/armR1 round 1 N 5.942835221e-07'),
 ('SR1', 'psi0', '0.0', 1.4192971962145862e-06, 'cycle6_store/stage0.json round.N_chi_alpha0'),
 ('SR1', 'psi0', '-0.121589', 9.455100396454302e-07, 'cycle6_store/stage0.json round.N_chi'),
 ('SR1', 'S1_c6c2', '0.0', 1.018831512884017e-06, 'cycle6c2_store/stage1.json round.N_chi_alpha0'),
 ('SR1', 'S1_c6c2', '-0.069515', 6.886196933169547e-07, 'cycle6c2_store/stage1.json round.N_chi'),
 ('T', 'X1', '0.0', 8.073042183396082e-07, 'cycle2_samp/result.json rounds.1.M_grade.E_FN_alpha0'),
 ('T', 'X1', '-0.123218', 6.026262604979454e-07, 'cycle2_samp/result.json rounds.1.map.N_out'),
 ('s2', 'X1', '0.0', 6.567935702861405e-06, 'rangelimit_6x6/roundmap_known/round_map.json start.N_alpha0'),
 ('s2', 'X1', '-0.1', 3.950334671820599e-06, 'rangelimit_6x6/roundmap_known/round_map.json start.N'),
 ('s2', 'psi0', '-0.1', 8.682592190211045e-06, 'rangelimit_6x6/rangelimit_A.json solves[alpha -0.1]'),
 ('s2', 'S1_lin_s1', '0.0', 7.584799480042648e-06, 'consol_6x6/round2/teacher/round_map.json start.N_alpha0'),
 ('s2', 'S1_lin_s1', '-0.1', 4.444332166878932e-06, 'consol_6x6/round2/teacher/round_map.json start.N'),
]
BROKEN = [('SR1', 'X1', '-0.125334'), ('T', 'X1', '-0.123218'), ('s2', 'X1', '-0.1')]
ok = True; out = []
D = {}
for f in ('SR1', 'T', 's2'):
    try: D[f] = json.load(open(f'{DAT}/leff_{f}.json'))
    except Exception as e: print(f'LEFF_GATE FAIL missing {DAT}/leff_{f}.json ({e})'); sys.exit(1)
    if D[f].get('status') != 'DONE': print(f'LEFF_GATE FAIL leff_{f}.json status {D[f].get("status")}'); sys.exit(1)
for f, tag, al, ref, srcs in REF:
    v = D[f]['tables'][tag]['N'][al]; rel = abs(v / ref - 1); good = rel < 1e-6; ok &= good
    out.append(f'  {f} {tag} alpha {al}: {v:.10e} vs {ref:.10e} rel {rel:.1e} {"ok" if good else "MISMATCH"} [{srcs}]')
for f, tag, al in BROKEN:
    v0 = D[f]['tables'][tag]['N']['0.0']; vk = D[f]['tables'][tag]['N'][al]; rel = abs(v0 / vk - 1); good = rel > 1e-2; ok &= good
    out.append(f'  broken {f} {tag}: K with alpha 0 = {v0:.6e} vs K = {vk:.6e} (rel {rel:.2f}) {"differs ok" if good else "DOES NOT DIFFER"}')
a0 = D['s2']['tables']['psi0']['N']['0.0']
print(f'LEFF_GATE {"PASS" if ok else "FAIL"} ({len(REF)} recorded values, {len(BROKEN)} broken cases); new: E_FN(A_0, s2, alpha 0) = {a0:.10e}')
print('\n'.join(out))
sys.exit(0 if ok else 2)
