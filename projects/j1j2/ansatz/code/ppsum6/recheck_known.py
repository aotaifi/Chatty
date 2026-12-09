"""recheck_known.py RUNDIR: recompute the known-case coefficient check of known.json with the 1/s factor on the class terms (copy6.py of
job 18585677 omitted it: t = u + a(H-E)u, u = psi_0 / s, so every coefficient carries 1/s). s from the same 2000-rep comparison as
copy6.Ctx.start (no table H needed). Writes c_predicted_fixed, c_vs_pred_fixed, s, PASS (old values kept under *_job)."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
import ppsum6lib as S, copy6 as C
R = sys.argv[1]; k = json.load(open(f'{R}/known.json'))
reps, amp, nrb = S.L6.load_sector()
u = np.load(C.V0); u = u / np.sqrt(np.dot(nrb * u, u))
rows = np.random.default_rng(7).choice(len(reps), 2000, replace=False)
w = S.values([C.f_start()], reps[rows].astype(np.uint64))[:, 0]; s = np.dot(w, u[rows]) / np.dot(u[rows], u[rows])
a, E = k['a'], None
c = np.array(k['T5']['c']); p_job = np.array(k['T5']['c_predicted'])
p = p_job.copy(); p[1:] = p[1:] / s
dev = float(np.abs(p - c).max() / np.abs(c).max())
k['T5'].update(c_predicted_job=p_job.tolist(), c_vs_pred_job=k['T5']['c_vs_pred'], c_predicted=p.tolist(), c_vs_pred=dev, s=float(s))
ok = k['T5']['resid2_over_step2'] < 1e-10 and dev < 1e-8 and k['v_r0_vs_576_rel'] < 1e-10 and k['target_vs_loop1'] < 1e-8
ok &= all(b['keep_norm'] < 1 - 1e-3 for b in k['broken'].values())
k['PASS_job'] = k['PASS']; k['PASS'] = bool(ok); k['recheck'] = 'recheck_known.py (1/s factor on class coefficients)'
json.dump(k, open(f'{R}/known.json', 'w'), indent=1, default=float)
print(f's {s:.6f} coefficient dev {dev:.2e} PASS {ok}')
