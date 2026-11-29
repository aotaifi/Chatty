#!/usr/bin/env python3
"""si_gate.py STEP ARM : gate of one c6_si job (STORAGE_PROBLEM.md 'LEARNED STAND-IN FOR THE WHOLE INNER SUM, 6x6, REGISTERED').
STEP in sig | cols | fit | grade, ARM in real | shuf. Reads only the job's own outputs; prints the numbers and, for grade, the registered branch.
Exit 0 when the step's outputs are complete and its own checks pass, 1 otherwise.
Registered lines (units 1e-6 per site, L_0 = N - 5.9428352e-07 under S_R1):
  real: Pass L_0 <= 0.12. Between 0.12-0.18, which triggers arm 2 if rho > 0.05. Kill (route): arm 1 >= 0.18 with rho <= 0.05.
  shuf (broken version): its columns must give L_0 >= 0.20."""
import sys, json, os, re
STEP, ARM = sys.argv[1], sys.argv[2]
RUN = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_si'; DAT = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_si'
LOG = f'{RUN}/logs/{STEP}_{ARM}.log'
def lines(p, pat):
    try: return [l.rstrip() for l in open(p) if re.search(pat, l)]
    except OSError: return []
ok = False
if STEP == 'sig':
    v = lines(LOG, 'VERDICT_C6SI_SIG DONE'); print('\n'.join(lines(LOG, 'GRADCHECK|EARLYSTOP|FINAL|TIMING|VERDICT')[-8:]))
    try:
        r = json.load(open(f'{DAT}/{ARM}/sig/fit.json'))
        print(f'sig {ARM}: steps {r["steps_run"]}/{r["nstep"]} early_stop {r["early_stop"]} gradcheck {r["grad_check_max_rel"]:.2e} val loss {r["final_val_loss"]:.4e} '
              f'eps_rms (true targets) train {r["eps_rms_true_train"]:.4f} val {r["eps_rms_true_val"]:.4f} t_S md5 {r["t_S_md5"]}')
        ok = bool(v) and r['grad_check_max_rel'] <= 1e-5
    except Exception as e: print('fit.json unreadable', e)
elif STEP == 'cols':
    v = lines(LOG, 'VERDICT_C6SI_COLS DONE')
    try:
        c = json.load(open(f'{DAT}/{ARM}/cols/cols.json')); e = json.load(open(f'{DAT}/{ARM}/cols/eps.json')); cw = list(e['corr_w'].values())[0]
        print(f'cols {ARM}: finite {c["finite"]} nbad {c["nbad"]} c1 {c["c1_range"]} c2 {c["c2_range"]} md5 c1 {c["c1_md5"]} c2 {c["c2_md5"]}')
        print(f'eps {ARM}: eps_rms {e["eps_rms"]:.4f} rho_pooled {e["rho_pooled"]:.4f} (R {e["var_ratio_R"]:.3f}, rowmean {e["rho_rowmean"]:.4f}); corr_w(c2_si, c2_0) {cw["corr_w"]:.4f}')
        ok = bool(v) and c['finite']
    except Exception as ex: print('cols/eps json unreadable', ex)
elif STEP == 'fit':
    v = lines(LOG, f'VERDICT_C6SI_FIT DONE {ARM}'); print('\n'.join(lines(LOG, 'PROGRESS')[-8:])); ok = bool(v)
elif STEP == 'grade':
    try:
        r = json.load(open(f'{RUN}/grade_{ARM}/result.json')); g = r['grades']; k = g['SR1/chi1'].get('known_rel'); L = g[f'SR1/{ARM}']['L'] * 1e6
        print(f'grade {ARM}: status {r["status"]} known_rel {k} N {g[f"SR1/{ARM}"]["N"]:.7e} L_0 {L:.4f} (1e-6/site)')
        rho = None
        try: rho = json.load(open(f'{DAT}/real/cols/eps.json'))['rho_pooled']
        except Exception: pass
        if ARM == 'real':
            b = 'PASS (L_0 <= 0.12)' if L <= 0.12 else (f'BETWEEN 0.12-0.18: arm 2 {"triggered" if rho is not None and rho > 0.05 else "NOT triggered"} (rho {rho})' if L < 0.18 else
                 f'KILL region (>= 0.18): route killed if rho <= 0.05 (rho {rho})')
        else: b = 'BROKEN CHECK OK (L_0 >= 0.20)' if L >= 0.20 else 'BROKEN CHECK FAILED (L_0 < 0.20): the shuffled stand-in did not lose c2'
        print(f'BRANCH {ARM}: {b}'); ok = r['status'] == 'DONE' and k is not None and k <= 1e-6
    except Exception as ex: print('result.json unreadable', ex)
print(f'GATE {STEP} {ARM}: {"OK" if ok else "NOT OK"}'); sys.exit(0 if ok else 1)
