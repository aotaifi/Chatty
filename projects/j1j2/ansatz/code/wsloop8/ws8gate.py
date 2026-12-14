#!/usr/bin/env python3
"""ws8gate.py KIND RUNDIR: verdict lines for the whole-state loop jobs.  KIND pool | k0 | brk | loop (r1 control or main) | vmc | r2.  Prints 'WS8GATE <KIND> PASS|FAIL <reason>' as the last line."""
import sys, json, os
kind, R = sys.argv[1], sys.argv[2]; J = lambda n: json.load(open(os.path.join(R, n)))
def out(ok, msg): print(f'WS8GATE {kind} {"PASS" if ok else "FAIL"} {msg}'); sys.exit(0)
try:
    if kind == 'pool':
        p = J('pool_known.json'); j = J('joint.json'); lan = p['E_t1_rel_K_FN']; er = p['E_t1_rel_err']
        ok = abs(lan - 9.7e-4) < 3 * (er ** 2 + 1.1e-4 ** 2) ** 0.5 and abs(p['D_1_analytic'] - p['D_1_direct_born']) < 4e-3
        out(ok, f'E_var[t1] rel K_FN {lan:.3e} +- {er:.1e} (known 9.7(1.1)e-4); D_1 analytic {p["D_1_analytic"]:.4e} direct {p["D_1_direct_born"]:.4e}; joint grid n {j["n"]}')
    r = J(f'loop_{sys.argv[3] if len(sys.argv) > 3 else kind}.json'); I = r['I_1_held_out']; e0 = r['E_psi0_fresh']
    if kind == 'k0':
        ok = I['infidelity'] < 1e-2 and abs(r['E_own'] - (-31.782981881)) < 4 * (r['E_own_err'] ** 2 + 0.0013 ** 2) ** 0.5
        out(ok, f'alpha 0 refit: held-out infidelity {I["infidelity"]:.3e}, E_own {r["E_own"]:.5f} +- {r["E_own_err"]:.1e} vs psi_0 -31.78298(13)')
    if kind == 'brk':
        ok = r['E_own'] - (-31.782981881) > 3 * r['E_own_err']
        out(ok, f'alpha flipped: E_own {r["E_own"]:.5f} +- {r["E_own_err"]:.1e} vs psi_0 -31.78298 (must be higher)')
    if kind == 'loop':
        okI = I['infidelity'] <= 1e-2; okE = I['frac_ess_min'] >= 0.02
        out(okI and okE, f'S1: held-out infidelity {I["infidelity"]:.3e} (<=1e-2) ESS frac {I["frac_ess_min"]:.3f} (>=0.02); D_1 mixture {r["D_1_mixture"]["infidelity"]:.3e} analytic {r["D_1_analytic"]:.3e}')
    if kind == 'vmc':
        v = J('vmc_psi1.json'); out(v['rc'] == 0, v['verdict'])
    if kind == 'r2':
        out(True, json.dumps(J('r2_psi1.json')['psi1_R2']))
except Exception as ex:
    out(False, f'exception {ex!r}')
