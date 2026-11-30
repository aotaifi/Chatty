"""s1_mixed_eval.py T64 TMIX FITMIX FIT64 OUT.json: stage 2 of the mixed f32/f64 pool targets (PLAN.md MIXED f32/f64 POOL TARGETS, REGISTERED).
Truth = the f64 targets T64 (r8x8_stage1/S1/targets): truth c1, truth FN weights (s1_8x8_lib.fn_weights on the truth c1), same ho split.
(1) held-out W-weighted rms of r_mixed-fit - c1_f64, r = FITMIX/r_all.npy (the fit on the MIXED targets, identical recipe and seed); control: the same number for r = FIT64/r_all.npy (the S1 fit on the f64 targets) must reproduce its fit_result rms_w_ho 6.201e-3.
    PASS iff rms_mixed <= 1.05 x 6.201e-3 (the S1 value, read from FIT64/fit_result.json); the ratio and the two-sided deviation are printed.
(2) rows with |c1_mixed - c1_f64| > 1e-2 on the full row set: count, summed truth W-share (train, held-out), their flags; plus the target-build wall (TMIX/progress.json, targets.log) vs the f64 build (T64/targets.log).
Prints 'MIXED_STAGE2 VERDICT PASS|FAIL ...' and writes OUT.json."""
import sys, os, json, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
T64, TM, FM, F64, OUT = sys.argv[1:6]
L = lambda D, k: np.load(f'{D}/{k}.npy'); meta = json.load(open(f'{T64}/meta.json')); n = meta['n']
c1t = L(T64, 'c1'); c1m = L(TM, 'c1'); ho = L(T64, 'ho'); chain = L(T64, 'chain'); src = L(T64, 'src'); lnB = L(T64, 'lnB'); flag = L(TM, 'flag')
for k in ('words', 'ho', 'chain', 'src', 'lnB', 'pool_row'): assert np.array_equal(L(T64, k), L(TM, k)), f'row set differs: {k}'
zp = np.load(meta['pool']); betas = zp['betas']; del zp; m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}; dec = S.decades_of(lnB, chain, meta['med2lnB'])
Wtr, _ = S.fn_weights(lnB, chain, betas, dec, c1t, ~ho, src, m_d); Who, _ = S.fn_weights(lnB, chain, betas, dec, c1t, ho, src, m_d)
Wtr_m, _ = S.fn_weights(lnB, chain, betas, dec, c1m, ~ho, src, m_d); Who_m, _ = S.fn_weights(lnB, chain, betas, dec, c1m, ho, src, m_d)
hi = np.nonzero(ho)[0]
def rms_ho(rfile):
    r = np.load(rfile).astype(np.float64); e = r[hi] - c1t[hi]; return float(np.sqrt(np.sum(Who[hi] * e ** 2))), r
rms_mix, r_mix = rms_ho(f'{FM}/r_all.npy'); rms_s1_ctrl, _ = rms_ho(f'{F64}/r_all.npy')
s1_val = json.load(open(f'{F64}/fit_result.json'))['rms_w_ho']; fm = json.load(open(f'{FM}/fit_result.json'))
bydec = {int(d): dict(n_ho=int((ho & (dec == d)).sum()), rms_mixfit=float(np.sqrt(np.mean((r_mix - c1t)[ho & (dec == d)] ** 2)))) for d in np.unique(dec)}
dd = c1m - c1t; bad = np.abs(dd) > 1e-2
hole = dict(n_rows=int(bad.sum()), frac=float(bad.mean()), W_share_train=float(Wtr[bad].sum()), W_share_ho=float(Who[bad].sum()), W_share_train_mixedW=float(Wtr_m[bad].sum()), n_flagged_among=int((bad & flag).sum()), n_unflagged_among=int((bad & ~flag).sum()),
            max_abs=float(np.abs(dd).max()), n_gt_1e1=int((np.abs(dd) > 1e-1).sum()), W_share_ho_gt_1e1=float(Who[np.abs(dd) > 1e-1].sum()), by_decade={int(d): int((bad & (dec == d)).sum()) for d in np.unique(dec[bad])},
            worst5=[dict(row=int(i), d=float(dd[i]), c1_f64=float(c1t[i]), Wtr=float(Wtr[i]), Who=float(Who[i]), flagged=bool(flag[i])) for i in np.argsort(-np.abs(dd))[:5]])
wdiff = dict(L1_Wtr=float(np.abs(Wtr - Wtr_m).sum()), L1_Who=float(np.abs(Who - Who_m).sum()))
def wall(D):
    pr = json.load(open(f'{D}/progress.json')); return pr.get('sec')
res = dict(rms_ho_truth_mixedfit=rms_mix, rms_ho_truth_s1_control=rms_s1_ctrl, s1_fit_result_rms=s1_val, ratio_to_s1=rms_mix / s1_val, dev_pct=100 * (rms_mix / s1_val - 1), rms_ho_fit_vs_c1mixed=fm['rms_w_ho'], baseline_r0_mixedfit=fm['rms_w_ho_baseline_r0'], hole=hole, weights_L1_diff_mixed_vs_truth=wdiff,
           build_wall_s_mixed=wall(TM), build_wall_s_f64=wall(T64), build_wall_ratio=wall(T64) / wall(TM), n_flagged=int(flag.sum()), frac_flagged=float(flag.mean()), by_decade=bydec, fit_steps=fm['steps'], fit_median_s_per_step=fm['median_s_per_step'])
pr = json.load(open(f'{TM}/progress.json')); res['build_pass1_s'] = pr.get('pass1_sec'); res['build_pass2_s'] = pr.get('pass2_sec')
ctrl_ok = abs(rms_s1_ctrl / s1_val - 1) < 1e-3; passed = bool(rms_mix <= 1.05 * s1_val and ctrl_ok); res['control_ok'] = ctrl_ok; res['verdict'] = 'PASS' if passed else 'FAIL'
json.dump(res, open(OUT, 'w'), indent=1)
print(f"MIXED_STAGE2 VERDICT {res['verdict']}: rms_ho(r_mixfit - c1_f64) {rms_mix:.4e} vs S1 {s1_val:.4e} (ratio {rms_mix / s1_val:.4f}, {res['dev_pct']:+.1f}%; control {rms_s1_ctrl:.4e}, ok {ctrl_ok}); |c1_mixed-c1_f64|>1e-2 on {hole['n_rows']} rows, W-share train {hole['W_share_train']:.3e} ho {hole['W_share_ho']:.3e}; build wall mixed {res['build_wall_s_mixed']:.0f}s vs f64 {res['build_wall_s_f64']:.0f}s ({res['build_wall_ratio']:.2f}x); flagged {res['frac_flagged']:.4f}")
