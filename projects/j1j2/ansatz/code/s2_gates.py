#!/usr/bin/env python3
"""s2_gates.py {consts|targets|fit} DIR: machine gates of the round-2 staging jobs (print S2_<JOB>_GATE PASS|FAIL lines)."""
import sys, os, json, numpy as np
S1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1'
job, D = sys.argv[1], sys.argv[2].rstrip('/')
L2 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2'
def out(ok, msg): print(f'S2_{job.upper()}_GATE ' + ('PASS' if ok else 'FAIL') + ' ' + msg); sys.exit(0 if ok else 1)
if job == 'consts':
    c = json.load(open(f'{D}/consts.json')); ok = np.isfinite([c['alpha'], c['E']]).all() and c['alpha'] < 0 and c['ESS'] > 0.5 * c['ns'] and abs(c['err']['alpha']) < 0.1 * abs(c['alpha'])
    m2, gm = c['check_m2_vs_gmean']; out(ok, f"alpha_2 {c['alpha']:.6f} +- {c['err']['alpha']:.1e}, E_2 {c['E']:.6f} +- {c['err']['E']:.1e} (M1: alpha -0.175432, E -31.915136), ESS {c['ESS']:.0f}/{c['ns']}, check <a^2> {m2:.5f} vs <g> {gm:.5f}")
if job == 'targets':
    SUB = np.load(sys.argv[3] if len(sys.argv) > 3 else '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2/inputs/sub450k.npz'); IDX = SUB['idx']
    n = json.load(open(f'{D}/progress.json'))['done']; EL = np.load(f'{D}/EL1.npy'); RX = np.load(f'{D}/r1x.npy'); LB = np.load(f'{D}/lnBre.npy'); N = len(EL); ce = np.load(f'{D}/chunk_audit.npy'); sm = json.load(open(f'{D}/audit_summary.json')); assert N == len(IDX)
    cr = np.load(f'{S1}/fit_lin_s1/r_all.npy')[IDX].astype(np.float64); cl = np.load(f'{S1}/targets/lBre.npy')[IDX]; ELb = np.load(f'{S1}/targets/EL.npy')[IDX]
    dr = float(np.max(np.abs(RX - cr))); dl = float(np.max(np.abs(LB - cl))); ok = n == N and np.isfinite(EL).all() and dr < 5e-2 and dl < 1e-8 and ce[:, 2].max() <= 2e-5 and sm['repaired_share'] <= 0.002 and sm['recheck_max_rel'] <= 1e-9
    out(ok, f'rows {n}/{N}, finite {bool(np.isfinite(EL).all())}, max|r_x - stage-1 r_all| {dr:.1e} (stage-1 fit used TF32), worst POST-repair audit err {ce[:, 2].max():.1e} (limit 2e-5; raw pre-repair worst {ce[:, 0].max():.1e}), repaired share {sm["repaired_share"]:.5f} (cap 0.002), one-swap recheck of {sm["recheck_rows"]} repaired rows max rel {sm["recheck_max_rel"]:.1e} (limit 1e-9), max|lnB - stored| {dl:.1e}, rms(E_L[psi_1] - E_L[B_0]) {float(np.sqrt(np.mean((EL - ELb) ** 2))):.3e}')
if job == 'fit':
    r = json.load(open(f'{D}/fit_result.json')); r1 = json.load(open(f'{S1}/fit_lin_s1/fit_result.json')); ok = np.isfinite(r['rms_w_ho']) and 'GATE_S2' in open(f'{D}/progress.txt').read()
    out(ok, f"round 2 held-out rms_w {r['rms_w_ho']:.5f} vs target-0 baseline {r['rms_w_ho_baseline_r0']:.5f} (ratio {r['ratio']:.3f}); round 1: {r1['rms_w_ho']:.5f} vs {r1['rms_w_ho_baseline_r0']:.5f} (ratio {r1['ratio']:.3f})")

if job == 'recheck':
    r = json.load(open(f'{D}/recheck.json')); ok_n = r['rows'] == r['rows_expected'] == 450049; ok_f = all(r['finite'].values()); i_ = r['i_uniform']; ii = r['ii_repaired']
    ok_i = i_['n_done'] >= 1000 and i_['max_rel'] <= 2e-5; ok_ii = ii['n'] > 0 and ii['max_rel'] <= 1e-9
    ok = ok_n and ok_f and ok_i and ok_ii
    msg = (f"rows {r['rows']} (expected 450049), finite {r['finite']}; (i) uniform one-swap recheck {i_['n_done']} rows: max rel {i_['max_rel']:.2e} (limit 2e-5), p99 {i_['p99_rel']:.1e}; "
           f"(ii) guard-repaired rows re-identified in {len(r['windows_rerun'])} windows ({r['repaired_rows_found']} rows of the log's {r['log_total_repaired']} total): max rel {ii['max_rel']} (limit 1e-9), two-swap rerun vs stored max rel {r['rerun_vs_stored_max_rel']:.1e}; "
           "job 4592975's audit summary was lost to a NameError after the last row and replaced by this independent one-swap recheck (amp lead's decision)")
    print('S2_TARGETS_RECHECK ' + ('PASS' if ok else 'FAIL') + ' ' + msg)
    if ok: print('S2_TARGETS_GATE PASS (from the one-swap recheck) ' + msg[:200])
    sys.exit(0 if ok else 1)
