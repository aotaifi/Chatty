"""r6k3_gate.py: mechanical reading of pfaffian_r6k3/readout/readout.json against PLAN_pfaffian.md "K=3 ROUND-6 TEST at 6x6" (the lead decides; thresholds only).
r_6 = (8.3319e-6 - e(theta_6)) / 5.0735e-6; reading: r_6 >= 0.40 restores (one fresh PP per round restores storage), r_6 <= 0.30 fit (the decline sits in the fit, not the class), between: partial.
Predictions (not gates): architecture angle r_6 ~0.45; lead 0.33-0.48, aug 2.4-2.7e-6.  K=2 R6: r_6 0.2505, bare 7.061e-6, aug 2.814e-6 (c* 3.9).
Also prints: both controls, fit steps == 1500, theta_R cluster vs local, lambda and mu of theta_6.   usage: python3 r6k3_gate.py [READOUT_JSON]"""
import sys, json
RJ = sys.argv[1] if len(sys.argv) > 1 else '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_r6k3/readout/readout.json'
d = json.load(open(RJ)); assert d.get('done'), 'readout not done'; assert d['control']['pass_'] and d['control_theta5']['pass_'], 'control failed'
a = 'k3'; V = d['verdict_numbers'][a]; th = d['theta'][a]; fit = json.load(open(f"{d['dirs'][a][0]}/cx_r1.json")); steps = fit.get('fit', {}).get('steps')
shaok = th['theta_R_cluster_sha256'] == th['theta_R_local_sha256'] or th['max_abs_diff_cluster_vs_local'] < 1e-12
print(f"controls: e(theta_4) rel {d['control']['rel']:.1e}, e(theta_5 pp2_s1) rel {d['control_theta5']['rel']:.1e}; arm read: {a} [{d['cluster'][a]}] npar {th['npar']} steps {steps}{'' if steps == 1500 else ' (NOT 1500)'} theta_R sha {'OK' if shaok else 'MISMATCH'}")
print(f"lambda(theta_6) {th.get('lambda_thetaR')}  mu(theta_6) {th.get('mu_thetaR')} (step 600 {th.get('mu_step600')}, final {th.get('mu_final')}); scan {d['tables'][a].get('scan_status')}")
print(d['verdict_line'])
print(f"prediction check: r_6 lead 0.33-0.48 {'in' if 0.33 <= V['r_6'] <= 0.48 else 'MISSED'}; aug 2.4-2.7e-6 {'in' if 2.4e-6 <= V['e_aug'] <= 2.7e-6 else 'MISSED'}")
