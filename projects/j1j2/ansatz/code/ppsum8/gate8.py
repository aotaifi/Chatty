"""gate8.py RUNDIR: verdict of the ppsum_8x8_fitK campaign state (run at every job end by job_finish.sh).
Checks: known.json pipeline PASS (identity-image grade = stored PP numbers); kA1 (64k if present) PASS; shuffled-target overlap < 0.1;
each fit_T<n>.json present and graded (or flagged budget_stop). Prints the table and the registered-line reading (item 54c):
ALIVE if some T has E_rel + 2 sigma... reported as E_rel with error vs 1e-4; T=5 prediction infidelity >= 1e-3 and E_rel >= 3e-4.
Verdict line: 'GATE8 PASS' (all present, checks pass), 'GATE8 PARTIAL: missing ...' (checks so far pass), 'GATE8 FAIL: ...'."""
import sys, os, json
R = sys.argv[1]; bad = []; miss = []
J = lambda f: json.load(open(f'{R}/{f}')) if os.path.exists(f'{R}/{f}') else None
k = J('known.json')
if k is None: miss.append('known')
else:
    print(f"known: pipeline {'PASS' if k['PASS_pipeline'] else 'FAIL'} (logamp {k['identity_vs_stored_logamp']:.1e}, EL {k['identity_vs_stored_EL']:.1e}); "
          f"pure PP on held-out: infidelity {k['identity_image']['infidelity']:.4e} +- {k['identity_image']['infidelity_err']:.1e}, E_rel {k['identity_image']['E_rel']:.4e} +- {k['identity_image']['E_rel_err']:.1e}; "
          f"T=1 zero steps (1024-image sum): infidelity {k['T1_zero_steps']['infidelity']:.4e} +- {k['T1_zero_steps']['infidelity_err']:.1e}, E_rel {k['T1_zero_steps']['E_rel']:.4e} +- {k['T1_zero_steps']['E_rel_err']:.1e}, sign dis {k['T1_zero_steps']['sign_dis']:.3e}")
    # per-row E_L tolerance 1e-6 abs (E_L ~ -20; 180k rows; first run's 1e-8 was below float64 row noise: max 4.2e-7 on one row, aggregates equal to 1e-14)
    pk = (k['identity_vs_stored_logamp'] < 1e-9 and k['identity_vs_stored_EL'] < 1e-6 and k['identity_vs_stored_sign'] == 0
          and abs(k['identity_image']['infidelity'] - k['stored_lnB_PP']['infidelity']) < 1e-10 and abs(k['identity_image']['E'] - k['stored_lnB_PP']['E']) < 1e-8)
    print(f"known pipeline (gate tolerance): {'PASS' if pk else 'FAIL'}")
    if not pk: bad.append('known pipeline')
a = J('kA1_64k.json') or J('kA1.json')
if a is None: miss.append('kA1')
else:
    print(f"K A1 weight {a['w_A1']:.6f} +- {a['w_A1_err']:.6f} on {a['nrows']} rows -> infidelity floor of any symmetric sum {1 - a['w_A1']:.3e}")
    if not a['PASS']: bad.append('kA1')
if not os.path.exists(f'{R}/kA1_64k.json'): miss.append('kA1_64k')
sh = J('fit_T1_shuffle.json')
if sh is None: miss.append('shuffle')
elif sh.get('budget_stop'): bad.append('shuffle budget stop')
else:
    print(f"broken (shuffled target): overlap {sh['held']['overlap']:.4f}, infidelity {sh['held']['infidelity']:.4f}")
    if sh['held']['overlap'] > 0.1: bad.append(f"shuffle overlap {sh['held']['overlap']:.3f} > 0.1")
for T in (1, 3, 5):
    f = J(f'fit_T{T}.json')
    if f is None: miss.append(f'T{T}'); continue
    if f.get('budget_stop'): bad.append(f'T{T} BUDGET STOP'); continue
    h = f['held']
    print(f"T={T}: infidelity {h['infidelity']:.4e} +- {h['infidelity_err']:.1e} (train {f['fit']['train_loss']:.3e}, to K's A1 part {f.get('infidelity_to_K_A1', float('nan')):.3e}), "
          f"E {h['E']:.5f} +- {h['E_err']:.5f}, E_rel {h['E_rel']:.4e} +- {h['E_rel_err']:.1e} (ESS {h['ESS']:.0f}), sign dis {h['sign_dis']:.3e} +- {h['sign_dis_err']:.1e}, "
          f"{f['dets_per_amplitude']} dets = {f['cost_rel_K']:.0f}x K, {f['fit']['iters']} it, fit {f['fit_core_h']:.0f} + grade {f['grade_core_h']:.0f} core-h")
    if h['E_rel'] < 1e-4: print(f"  T={T}: E_rel < 1e-4 -> ALIVE line reached (registered 54c)")
    if T == 5:
        print(f"  T=5 vs prediction (infidelity >= 1e-3 and E_rel >= 3e-4): infidelity {'>=' if h['infidelity'] >= 1e-3 else '<'} 1e-3, E_rel {'>=' if h['E_rel'] >= 3e-4 else '<'} 3e-4")
for st in ('pp_id', 'pp_sym', 'fit_T1'):
    x = J(f'vmc_{st}.json')
    if x: print(f"own-sample VMC {st}: E {x['E']:.5f} +- {x['E_err']:.5f}, rel to E_K {x['E_rel']:.3e} +- {x['E_rel_err']:.1e} (with E_K error {x['E_rel_err_with_EK']:.1e}); stop {x['stop']}; {x['verdict']}")
hl = J('hill_fit_T1.json')
if hl: print('Hill index of |S/K|^2 (fit_T1, K held-out rows): ' + ', '.join(f'{k} {v:.3g}' for k, v in hl.items()))
v = 'GATE8 FAIL: ' + '; '.join(bad) if bad else ('GATE8 PARTIAL: missing ' + ', '.join(miss) if miss else 'GATE8 PASS')
print(v); sys.exit(1 if bad else 0)
