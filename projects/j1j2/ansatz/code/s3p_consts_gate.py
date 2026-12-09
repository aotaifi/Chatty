#!/usr/bin/env python3
"""s3p_consts_gate.py known|broken RUNDIR: runs s3p_pool_moments.py combine on RUNDIR/out (w from B_0's consts.json), then grades vs B_0's recorded vmc_moments values
(r8x8_poor/consts/B0/out/vmc_s1.json: alpha -0.1756348(4083), E -31.882933(1718) total, var 0.17021(1087) total, check_h2 0.899(76)).
known : PASS = alpha and E within 3 combined sigma, check_h2 consistent with 1 or 0.899(76) (3 sigma), the two halves agree (quotable rc 0, alpha halves |z|<3).
d3    : no reference; w from RUNDIR-independent stage A json (consts/stageA/out/stageA_01000.json); PASS = quotable rc 0, alpha halves |z|<3, check_h2 finite (prints alpha, E/N, var, check_h2 with errors).
broken: PASS (= the test can fail) = lndev >= 1e-5 or any of alpha, E, var off by > 5 combined sigma, or check_h2 > 5 sigma from both 1 and 0.899."""
import sys, os, json, subprocess, numpy as np
mode, run = sys.argv[1], os.path.abspath(sys.argv[2]); R = f'{run}/R.json'
W_JSON = '/project/theorie/a/A.Otaifi/runs/j1j2/d3_8x8/consts/stageA/out/stageA_01000.json' if mode == 'd3' else '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/inputs/consts.json'
CODE = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/s3p_pool_moments.py'
r = subprocess.run([sys.executable, CODE, 'combine', '--dir', f'{run}/out', '--out', R, '--w_json', W_JSON, '--consts', f'{run}/consts_{mode}.json'], capture_output=True, text=True)
if r.returncode: print(f'S3P_CONSTS_{mode.upper()}_GATE FAIL combine crashed:', r.stderr[-600:]); sys.exit(1)
d = json.load(open(R)); P = d['pooled']; N = 64
if mode == 'd3':
    h, he = P['check_h2']['s2_over_s2b'], P['check_h2']['err']; zh = d['alpha_halves_agree_z']
    ok = d['quotable_rc'] == 0 and abs(zh) < 3 and np.isfinite(h) and np.isfinite(he)
    print('S3P_CONSTS_D3_GATE', 'PASS' if ok else 'FAIL', f"alpha {P['alpha']['value']:.6f}+-{P['alpha']['err']:.1e} | E/N {P['E_site']['value']:.6f}+-{P['E_site']['err']:.1e} (E {P['E_site']['value']*N:.5f}+-{P['E_site']['err']*N:.1e}) | var {P['var_site']['value']*N:.5f}+-{P['var_site']['err']*N:.1e} total | check_h2 {h:.4f}+-{he:.4f} | halves alpha z={zh:+.2f} quotable_rc={d['quotable_rc']} | lndev {d['lndev_max']:.1e} | rows {d['n_rows']} tasks {d['n_tasks']} | w from {W_JSON}")
    print(r.stdout.strip()); sys.exit(0 if ok else 1)
ref = dict(alpha=(-0.175634782955588, 0.00408313045140711), E=(-31.882932572645288, 0.0017183685121578726), var=(0.17021034621387704, 0.010869301712601344))
got = dict(alpha=(P['alpha']['value'], P['alpha']['err']), E=(P['E_site']['value'] * N, P['E_site']['err'] * N), var=(P['var_site']['value'] * N, P['var_site']['err'] * N))
z = {k: (got[k][0] - ref[k][0]) / np.hypot(got[k][1], ref[k][1]) for k in ref}
h, he = P['check_h2']['s2_over_s2b'], P['check_h2']['err']; z_h1 = (h - 1) / he; z_h0 = (h - 0.899) / np.hypot(he, 0.0762)
zh = d['alpha_halves_agree_z']; lnd = d['lndev_max']
num = ' | '.join(f'{k} {got[k][0]:.6f}+-{got[k][1]:.1e} vs B0 {ref[k][0]:.6f}+-{ref[k][1]:.1e} z={z[k]:+.2f}' for k in ref) + f' | check_h2 {h:.3f}+-{he:.3f} z(1)={z_h1:+.2f} z(0.899)={z_h0:+.2f} | halves alpha z={zh:+.2f} quotable_rc={d["quotable_rc"]} | lndev {lnd:.1e} | rows {d["n_rows"]} tasks {d["n_tasks"]}'
if mode == 'known':
    ok = abs(z['alpha']) < 3 and abs(z['E']) < 3 and (abs(z_h1) < 3 or abs(z_h0) < 3) and d['quotable_rc'] == 0 and abs(zh) < 3 and lnd < 1e-5
    print('S3P_CONSTS_KNOWN_GATE', 'PASS' if ok else 'FAIL', num)
else:
    which = [k for k in z if abs(z[k]) > 5] + (['check_h2'] if min(abs(z_h1), abs(z_h0)) > 5 else []) + (['lndev'] if lnd >= 1e-5 else [])
    print('S3P_CONSTS_BROKEN_GATE', 'PASS' if which else 'FAIL', '(test can fail; failed on: %s)' % (','.join(which) or 'nothing'), num)
print(r.stdout.strip())
