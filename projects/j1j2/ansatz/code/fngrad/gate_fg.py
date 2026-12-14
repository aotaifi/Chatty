"""gate_fg.py RUNDIR STAGE : STAGE tables|acc|eval.  prints one verdict line"""
import sys, os, json
R, stage = sys.argv[1:3]; fails = []; parts = []
if stage == 'tables':
    for st in ('A', 'PA'):
        p = f'{R}/tables_{st}.json'
        if not os.path.exists(p): fails.append(f'{st} missing'); continue
        d = json.load(open(p))
        if abs(d['E_FN_diff_to_record']) > 2e-8: fails.append(f'{st} start E_FN off record')
        if d['known_const_rho_maxabs'] > 1e-12: fails.append(f'{st} rho=const not zero')
        if d['pair_form_identity']['rel'] > 1e-8: fails.append(f'{st} pair-form identity {d["pair_form_identity"]["rel"]:.1e}')
        if abs(d['g_dot_psi']) > 1e-10: fails.append(f'{st} g.psi {d["g_dot_psi"]:.1e}')
        parts.append(f'{st}: E_FN {d["E_FN_site"]:.4e} ess {d["sample"]["ess"]:.3g} solver-prec {d["solver_precision_G_rel_tol1e-7_vs_1e-9"]:.1e}')
elif stage == 'acc':
    for st in ('A', 'PA'):
        for h in (0, 1):
            p = f'/scratch/a/A.Otaifi/fngrad_data/acc_{st}_h{h}.npz'
            if not os.path.exists(p): fails.append(f'{p} missing')
    parts.append('acc files present')
else:
    p = f'{R}/eval_results.json'
    if not os.path.exists(p): fails.append('eval_results.json missing')
    else: d = json.load(open(p)); parts.append(f'{len(d.get("points", []))} exact points'); 
    if os.path.exists(p) and not json.load(open(p)).get('done'): fails.append('eval not done')
print(f'FNGRAD {stage.upper()} GATE ' + ('FAIL: ' + '; '.join(fails) + ' || ' if fails else 'PASS: ') + ' | '.join(parts))
