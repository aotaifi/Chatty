"""gate6.py: verdict of a ppsum_6x6 job.  usage: python gate6.py timing RUNDIR | python gate6.py arm RUNDIR ARM
timing: known.json PASS (T0 = 5 classes represent round 1 exactly: resid^2/step^2 < 1e-10, coefficients = (1 - a(27+E), -18 a J_c) to 1e-8,
        every broken version (drop one class; 3-term J1x/J2 and J1x/J1y) keeps < 1 - 1e-3) and fixed5 round 1 graded (sampled known case:
        PASS if keep_E > 0.99 and keep_norm > 0.99, else 'SAMPLED KNOWN CASE FAIL'); FN solves converged (res < 1e-6).
arm:    every planned round (3, or stopped by the rule; control T = 3, 5, 6, 7) graded with converged FN -> PASS + table."""
import sys, json, os
R = sys.argv[2]; bad = []
def table(j):
    for r in j['rounds']:
        if 'round' in r:
            print(f"round {r['round']} T {r['T']}: keep E {r['keep_E']:.4f} norm {r['keep_norm']:.4f} (exact-c {r['keep_E_exact_c']:.4f}) E rel {r['E_rel']:.4e} "
                  f"FN rel {r['EFN_rel']:.4e} (loop {r.get('bench_loop_FN')}, Lanczos {r.get('bench_lanczos_FN')}) dis {r['dis_gs_weight']:.3e} "
                  f"train/val {r['fit']['train_loss']:.2e}/{r['fit']['val_loss']:.2e}")
        else:
            print(f"control T {r['T']}: E rel {r['E_rel']:.4e} FN rel {r['EFN_rel']:.4e} overlap {r['overlap']:.6f} dis {r['dis_gs_weight']:.3e}")
        if (r.get('fn_res') or 1) > 1e-6: bad.append(f"FN res {r.get('fn_res')}")
if sys.argv[1] == 'timing':
    k = json.load(open(f'{R}/known.json')) if os.path.exists(f'{R}/known.json') else {}
    print('known:', {x: k.get(x) for x in ('E_start', 'v_r0_vs_576_rel', 'target_vs_loop1')}, 'T5', {x: k.get('T5', {}).get(x) for x in ('keep_norm', 'keep_E', 'resid2_over_step2', 'c_vs_pred')})
    for b, v in k.get('broken', {}).items(): print(f"  broken {b}: keep norm {v['keep_norm']:.6f} keep E {v['keep_E']:.6f}")
    if not k.get('PASS'): bad.append('known not PASS')
    j = json.load(open(f'{R}/fixed5.json')) if os.path.exists(f'{R}/fixed5.json') else {'rounds': []}
    if not j['rounds']: bad.append('fixed5 round 1 missing')
    else:
        table(j); r = j['rounds'][0]
        if not (r['keep_E'] > 0.99 and r['keep_norm'] > 0.99): bad.append(f"SAMPLED KNOWN CASE FAIL keep E {r['keep_E']:.4f} norm {r['keep_norm']:.4f}")
elif sys.argv[1] == 'inv':
    k = json.load(open(f'{R}/inv_known4.json')) if os.path.exists(f'{R}/inv_known4.json') else {}
    if not k.get('PASS'): bad.append('inv known4 not PASS')
    j = json.load(open(f'{R}/invariant.json')) if os.path.exists(f'{R}/invariant.json') else {'graded': {}}
    for T in (1, 2, 4, 8):
        g = j['graded'].get(f'T{T}')
        if not g: bad.append(f'T{T} not graded'); continue
        print(f"invariant T={T} {'/'.join(g['assign'])}: keep norm {g['keep_norm_full']:.4f}, A1 proj keep E {g['keep_E_P']:.4f}, E rel {g['E_P_rel']:.4e}, FN rel {g['EFN_P_rel']:.4e}, A1 weight {g['A1_weight']:.4f}, dis {g['dis_gs_weight']:.3e}")
        if (g.get('fn_res') or 1) > 1e-6: bad.append(f"FN res T{T}")
else:
    A = sys.argv[3]; j = json.load(open(f'{R}/{A}.json')) if os.path.exists(f'{R}/{A}.json') else {'rounds': []}
    table(j); need = 4 if A.startswith('control') else 3
    if len(j['rounds']) < need and not j.get('stopped'): bad.append(f"{len(j['rounds'])}/{need} rounds")
    if j.get('stopped'): print('stopped:', j['stopped'])
print('COPY6 GATE ' + ('PASS' if not bad else 'FAIL: ' + '; '.join(bad)))
sys.exit(0 if not bad else 1)
