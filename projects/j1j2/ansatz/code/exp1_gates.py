#!/usr/bin/env python3
"""exp1_gates.py {consts|targets|fit|grade} DIR [ARM]: GATE commands of the experiment-1 sub-jobs (called from each run dir's ANALYSIS_BRIEF.md; plain text output = gate_output.txt)."""
import sys, os, json, glob, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
kind, D = sys.argv[1], sys.argv[2]
MED = -67.03209121446969; LN10 = np.log(10.0); T1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'


def consts():
    c = json.load(open(f'{D}/out/consts.json')); p = json.load(open(f'{D}/out/vmc_pooled.json')); st = json.load(open(f'{D}/out/stage_A.json'))
    ok = np.isfinite(c['alpha']) and -1 < c['alpha'] < 0 and abs(c['E'] / 64 + 0.4985) < 3e-3 and abs(complex(*c['w'])) > 0.999 and st['im_weight'] < 1e-6 and 0.8 < p['check_h2']['s2_over_s2b'] < 1.2
    print(f'EXP1_CONSTS {"PASS" if ok else "FAIL"} alpha_S {c["alpha"]:.10f} +- {p["alpha"]["err"]:.1e} E_S {c["E"]:.9f} (E/site {c["E"] / 64:.7f} +- {p["per_site"]["E"]["err"]:.1e}) w {c["w"]} im_weight {st["im_weight"]:.1e} var/site {p["per_site"]["var"]["value"]:.3e} E1(Lanczos p=1)/site {p["per_site"]["E1"]["value"]:.7f} sweeps {p["sweeps_by_seed"]}; M1 consts.json: alpha -0.1754318715 E -31.915135844 (checks alpha in (-1,0), |E/site + 0.4985| < 3e-3)')


def targets():
    log = open(f'{D}/targets.log').read() if os.path.exists(f'{D}/targets.log') else ''; done = 'EXP1_TARGETS DONE' in log
    lS = np.load(f'{D}/lBreS.npy'); lnB = np.load(f'{D}/lnB.npy'); EL = np.load(f'{D}/EL.npy'); src = np.load(f'{D}/src.npy'); chain = np.load(f'{D}/chain.npy'); ph = json.load(open(f'{D}/phase.json')); n = len(lS)
    dec = np.floor((2 * lnB - MED) / LN10).astype(int); born = (src == 1) | (chain == 0); rho = np.exp(2 * (lS - lnB)); Wd = {}
    from s1_weights import fn_weights  # decade W shares of the M1 pool (the fit's weights.npz): used only to weight the decades
    z = np.load('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/fit_lin_s1/weights.npz'); W = z['Wtr'] + z['Who']; ess = {}; decF = np.floor((2 * np.load(f'{T1}/lnB.npy') - MED) / LN10).astype(int); NFULL = len(decF)
    for d in np.unique(dec):
        m = (dec == d) & born; r = rho[m]
        if m.sum() > 10: ess[int(d)] = (float(r.sum() ** 2 / (m.sum() * (r ** 2).sum())), float(W[decF == d].sum()))
    bulk = [d for d in ess if -2 <= d <= 3]; wb = np.array([ess[d][1] for d in bulk]); fb = np.array([ess[d][0] for d in bulk]); mean_b = float((wb * fb).sum() / wb.sum())
    ok = done and n == NFULL and np.isfinite(EL).all() and ph['angle_mod_pi'] < 1e-6
    print(f'EXP1_TARGETS_GATE {"PASS" if ok else "FAIL"} n={n} done={done} nonfinite_EL={int((~np.isfinite(EL)).sum())} w_moments_angle_mod_pi={ph["angle_mod_pi"]:.1e} E_S_born_mean/site={ph["E_S_born_mean_site"]:.7f}')
    print(f'ESS per decade (|S|^2/|B0|^2 reweighting of the Born rows, FULL pool): ' + ' '.join(f'{d}:{100 * ess[d][0]:.1f}%' for d in sorted(ess)))
    print(f'REWEIGHT bulk (decades -2..3) W-weighted ESS {100 * mean_b:.1f}% min {100 * fb.min():.1f}% (rule: reuse if >= 30%): {"REUSE OK" if fb.min() >= 0.3 else "RESAMPLE"}')


def fit():
    pr = open(f'{D}/progress.txt').read() if os.path.exists(f'{D}/progress.txt') else ''
    ls = [l for l in pr.splitlines() if l.startswith('LINSHARE')]; fd = [l for l in pr.splitlines() if 'FIT_DONE' in l]
    print(ls[-1] if ls else 'LINSHARE: none'); print(fd[-1] if fd else 'FIT_DONE: none')
    if fd and 'NOFIT' in fd[-1]: print('EXP1_FIT_GATE NOFIT (copy-net linear share < 0.1: the class question goes to FN-lead)'); return
    r = json.load(open(f'{D}/real/fit_result.json')); s = json.load(open(f'{D}/shuf/fit_result.json'))
    rr, rs = r['ratio'], s['ratio']; ok = rr <= 0.9 and rs >= 3 * rr or rs >= 0.9
    print(f'EXP1_FIT_GATE {"PASS" if ok else "FAIL"} arch {r["arch"]} real held-out rms ratio to net=0 {rr:.4f} (rms {r["rms_w_ho"]:.5f} vs {r["rms_w_ho_baseline"]:.5f}); shuffled-input arm {rs:.4f} (must be >= 3x worse than real: {rs / max(rr, 1e-9):.1f}x); s/step {r["median_s_per_step"]}')


def grade():
    arm = sys.argv[3]; ch = [np.load(f) for f in sorted(glob.glob(f'{D}/out/{arm}_[0-9]/E_mix.npy'))]
    done = open(f'{D}/out/grade_done.txt').read() if os.path.exists(f'{D}/out/grade_done.txt') else ''
    nrc0 = sum(1 for l in done.splitlines() if ' rc=0 ' in l)
    import Kbase_analyze as KA
    if len(ch) == 4:
        r = KA.errors(ch); print(f'GRADE {arm}[S] E/site {r["mean"]:.7f} +- {r["err_done"]:.1e} blocks {r["blocks"]} tail MAD {" ".join(f"{x:.1f}" for x in r["mad"])}')
    print(f'EXP1_GRADE_GATE {arm} {"PASS" if nrc0 == 4 and len(ch) == 4 else "FAIL"} chains_rc0={nrc0} chains_with_E_mix={len(ch)}')


{'consts': consts, 'targets': targets, 'fit': fit, 'grade': grade}[kind]()
