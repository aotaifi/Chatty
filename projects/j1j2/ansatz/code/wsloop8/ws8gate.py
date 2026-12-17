#!/usr/bin/env python3
"""ws8gate.py KIND RUNDIR: verdict lines for the whole-state loop jobs.  KIND pool | k0 | brk | loop (r1 control or main) | vmc | r2.  Prints 'WS8GATE <KIND> PASS|FAIL <reason>' as the last line."""
import sys, json, os
kind, R = sys.argv[1], sys.argv[2]; J = lambda n: json.load(open(os.path.join(R, n)))
def out(ok, msg): print(f'WS8GATE {kind} {"PASS" if ok else "FAIL"} {msg}'); sys.exit(0)
try:
    if kind == 'joint':
        j = J('joint.json'); b = j['best_per_c']; out(True, 'JOINT ' + json.dumps({c: (round(v['s_opt'], 3), round(v['rel_K_FN'], 6)) for c, v in b.items()}) + f' alpha_L {j["alpha_L"]}')
    if kind == 'sdsel':
        r = J('sel_r4.json'); out(r['known_identity_max_rel'] < 1e-8 and len(r['chosen16']) == 16, 'SEL E_psi3 %.5f held16 %.3f train16 %.3f known %.1e chosen %s' % (r['E_mean_EL'], r['held_y']['16']['held'], r['held_y']['16']['train'], r['known_identity_max_rel'], [c['b'] for c in r['chosen16']]))
    if kind == 'sdg':
        r = J('sdgtest.json'); out(r['ratio_max_rel_err_vs_cpu'] < 1e-8 and r['a0_rate_max_abs_diff'] < 1e-9 and r['a0_d_max_abs_diff'] < 1e-9, 'SDG ratio err %.2e a0 rate %.2e d %.2e s/call plain %.3f seeded %.3f ratio %.2f' % (r['ratio_max_rel_err_vs_cpu'], r['a0_rate_max_abs_diff'], r['a0_d_max_abs_diff'], r['s_per_call_plain_P0'], r['s_per_call_seeded'], r['ratio_seeded_over_plain']))
    if kind == 'sdloop':
        tg = sys.argv[3]; r = J(f'loop_{tg}.json'); I = r['I_held_out']; ks = r['kept_share_var']
        okS1 = I['infidelity'] <= 1e-2 and I['frac_ess_min'] >= 0.02
        out(okS1, '%s S1: held-out I %.3e (<=1e-2) ESS frac %.3f; D mixture %.3e analytic %.3e; E_own %.5f +- %.1e E_start %.5f kept_share_var %.3f; max|a| %.3e; sign dis K %.4f (start %.4f); cancel q<0.1 rows %d loss share %.3f' % (tg, I['infidelity'], I['frac_ess_min'], r['D_mixture']['infidelity'], r['D_analytic'], r['E_own'], r['E_own_err'], r['E_start_fresh'], ks['share'], max(abs(x) for x in r['a']), r['sign_disagreement_K'], r['sign_disagreement_K_start'], r['cancel']['n_q_lt_0.1'], r['cancel']['loss_share_q_lt_0.1']))
    if kind == 'pool':
        p = J('pool_known.json'); j = J('joint.json'); lan = p['E_t1_rel_K_FN']; er = p['E_t1_rel_err']
        ok = abs(lan - 9.7e-4) < 3 * (er ** 2 + 1.1e-4 ** 2) ** 0.5 and abs(p['D_1_analytic'] - p['D_1_direct_born']) < 4e-3
        out(ok, f'E_var[t1] rel K_FN {lan:.3e} +- {er:.1e} (known 9.7(1.1)e-4); D_1 analytic {p["D_1_analytic"]:.4e} direct {p["D_1_direct_born"]:.4e}; joint grid n {j["n"]}')
    r = J(f'loop_{sys.argv[3] if len(sys.argv) > 3 else kind}.json') if kind in ('k0','brk','loop') else {}; I = r.get('I_1_held_out'); e0 = r.get('E_psi0_fresh')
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
    if kind == 'rloop':
        tg = sys.argv[3]; r = J(f'loop_{tg}.json'); I = r['I_held_out']; ch = r['choice']; known = r.get('known', '')
        okS1 = I['infidelity'] <= 1e-2 and I['frac_ess_min'] >= 0.02
        msg = f'{tg} S1: held-out I {I["infidelity"]:.3e} (<=1e-2) ESS frac {I["frac_ess_min"]:.3f} (>=0.02); D mixture {r["D_mixture"]["infidelity"]:.3e} analytic {r["D_analytic"]:.3e}; E_own {r["E_own"]:.5f} +- {r["E_own_err"]:.1e}, E_start {r["E_start_fresh"]:.5f}; alpha {r["alpha_used"]:.5f} c {r["c_used"]}'
        if known == 'k0': out(I['infidelity'] <= 2e-3 and abs(r['E_own'] - r['E_start_fresh']) < 0.03, 'KNOWN alpha=0 refit: ' + msg)
        if known == 'brk': out(r['E_own'] > r['E_start_fresh'] + 3 * r['E_own_err'], 'KNOWN alpha flipped (E_own must be higher than E_start): ' + msg)
        out(okS1, msg)
    if kind == 'fn':
        import glob, argparse, numpy as np
        sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools'); import quotable as Q
        fs = sorted(glob.glob(os.path.join(R, 'grade', 'ST_*', 'E_mix.npy'))); ser = [np.load(f) for f in fs]; names = [os.path.basename(os.path.dirname(f)) for f in fs]
        rc, lines = Q.check_series('E_mix/site stored psi_1', ser, names=names); val, err, fails, info = Q.run_series(argparse.Namespace(files=names, burn=0, plot=None), ser)
        K = -0.4989409; rel = (val - K) / abs(K); er = err / abs(K)
        out(rc == 0 and len(ser) >= 2, f'FN stored psi_1 {val:.6f} +- {err:.2e}/site rel above K {rel:.4e} +- {er:.1e} chains {len(ser)} blocks {[len(x) for x in ser]} S2 line 1.9e-3 ' + ('FIRES' if rel > 1.9e-3 else 'ok') + ' :: ' + lines[0])
    if kind == 'sdgrade':
        import glob, argparse, numpy as np
        sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools'); import quotable as Q
        GB = sys.argv[3]; K = -0.4989409; MB = 260; BURN = 30
        def arm(g):
            ser, names = [], []
            for d in sorted(glob.glob(os.path.join(g, 'ST_*')), key=lambda t: int(t.rsplit('_', 1)[1])):
                p_ = os.path.join(d, 'blocks.jsonl')
                if not os.path.exists(p_): continue
                v = [json.loads(l)['emix'] / 64 for l in open(p_) if l.strip().endswith('}')]
                if len(v) - BURN >= MB: ser.append(np.array(v[BURN:BURN + MB])); names.append(d.rstrip('/') + '/E_mix')
            return ser, names
        A, na = arm(os.path.join(R, 'grade')); B, nb = arm(GB); rca, la = Q.check_series('seeded', A, names=na); rcb, lb = Q.check_series('psi_3', B, names=nb)
        ns = argparse.Namespace(a=na, b=nb, paired=False, burn=0, plot=None, name='D', chain_p=None); val, err, fails, info = Q.run_diff(ns, A, B); rel = val / abs(K); er = err / abs(K); gain = -rel
        verdict = 'PASS' if (gain > 3 * er and rca == 0 and rcb == 0 and not fails) else ('KILL' if (gain < 3e-5 and er <= 2.5e-5) else 'OPEN')
        out(rca == 0 and rcb == 0 and not fails and len(A) >= 2 and len(B) >= 2, f'SDGRADE chains seeded {len(A)} psi_3 {len(B)} D=(E_seed-E_psi3)/|K| {rel:.4e} +- {er:.2e} gain {gain:.4e} ({gain / er:.1f} sigma) verdict {verdict} (PASS gain>3sigma; KILL gain<3e-5 at sigma<=2.5e-5) fails {len(fails)} quotable seeded rc {rca} psi_3 rc {rcb}')
    if kind == 'r2rows':
        k = J('r2_rows.json'); out(True, json.dumps({'psi_R2': k['psi_R2'], 'known': {r: v['R2_held'] for r, v in k['known_combination'].items()}, 'permuted': {r: round(v['R2_held'], 3) for r, v in k['broken_permuted_EL'].items()}}))
    if kind == 'r2known':
        k = J('r2_known.json'); a = max(v['R2_heldout'] if isinstance(v, dict) and 'R2_heldout' in v else -9 for v in [k['known_combination']]) if False else None
        out(True, json.dumps({'known_combination': k['known_combination'], 'broken_permuted_EL': k['broken_permuted_EL']})[:400])
    if kind == 'r2':
        out(True, json.dumps(J('r2_psi1.json')['psi1_R2']))
except Exception as ex:
    out(False, f'exception {ex!r}')
