"""r1_gate.py RUN: gate of the R1 GPU fit (PLAN_pfaffian.md "R1"); no Monte Carlo (deterministic fit + exact table), quotable.py does not apply.
Prints one VERDICT line: FIT OK (cx_r1.json done, no stop, la_table.npy present, finite, one value per orbit) or FIT NOT OK (why),
then steps, converged/reason, s/step, held-out loss start/end, table seconds.  The physics gate (E_FN[B_1], c scan, tau/Delta) is the CPU
readout at s1 that follows (PLAN "R1"), not this script."""
import sys, os, json, hashlib
import numpy as np
RUN = sys.argv[1]; j = json.load(open(f'{RUN}/cx_r1.json')); why = []
if not j.get('done'): why.append('cx_r1.json not done')
if j.get('stop'): why.append('stop: ' + str(j['stop']))
lt = f'{RUN}/round_1/la_table.npy'; info = ''
if not os.path.exists(lt): why.append('round_1/la_table.npy not pulled')
else:
    a = np.load(lt); nf = int((~np.isfinite(a)).sum())
    if a.shape != (15804956,): why.append(f'la_table shape {a.shape}')
    if nf: why.append(f'la_table non-finite {nf}')
    info = f'la_table sha256 {hashlib.sha256(open(lt, "rb").read()).hexdigest()[:16]} min {np.nanmin(a):.3f} max {np.nanmax(a):.3f}'
f = j.get('fit', {})
print('VERDICT: ' + ('FIT OK' if not why else 'FIT NOT OK: ' + '; '.join(why)))
print(f'steps {f.get("steps")} converged {f.get("converged")} s/step {f.get("median_sec_per_step")} fit_sec {f.get("fit_sec")} table_sec {f.get("table_sec")} total {j.get("sec")}')
c = f.get('L_ho_curve') or []
if c: print(f'held-out loss step {c[0][0]} {c[0][1]:.4e} -> step {c[-1][0]} {c[-1][1]:.4e}')
print('reason: ' + str(f.get('reason'))[:300]); print(info)
