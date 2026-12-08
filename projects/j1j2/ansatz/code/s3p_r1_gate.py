#!/usr/bin/env python3
"""s3p_r1_gate.py OUT [--selftest]: GATE of the round-1 copy fit: the fit CONVERGED = loss curve flat over the last 10% of the steps, for the best lambda of fit_result.json.
Flat (my thresholds, stated in the brief): (a) held-out rms_w curve (ho_curve, every ho_every steps): over the points at step >= 0.9*steps, (max - min)/mean <= 0.03 and no monotone drift larger than 2%
(|mean of last half - mean of first half| / mean <= 0.02); (b) training loss in progress.txt (lam = best, every 1000 steps) over the last 10%: |last - first| / mean <= 0.10 is NOT required (noisy minibatch loss);
the minibatch loss is checked as: mean of last half vs first half of the window within 10%.  Also: GATE_S3FIT line present, files fit_result.json, d_all.npy, theta_best.npy, all d finite.
--selftest: a flat curve must PASS, a still-falling curve (3% per 500 steps in the window) must FAIL, a curve with a final jump must FAIL."""
import sys, json, re, os
import numpy as np
def check_curve(curve, steps, tol_rng=0.03, tol_drift=0.02):
    c = np.asarray(curve, float); m = c[:, 0] >= 0.9 * steps; v = c[m, 1]
    if len(v) < 4: return False, f'only {len(v)} points in the last 10%'
    rng = (v.max() - v.min()) / v.mean(); h = len(v) // 2; drift = abs(v[h:].mean() - v[:h].mean()) / v.mean()
    return (rng <= tol_rng and drift <= tol_drift), f'last-10% held-out rms_w: n {len(v)} range/mean {rng:.4f} (<= {tol_rng}) drift {drift:.4f} (<= {tol_drift})'
def check_loss(steps_loss, steps, tol=0.10):
    a = np.asarray(steps_loss, float); m = a[:, 0] >= 0.9 * steps; v = a[m, 1]
    if len(v) < 4: return False, f'only {len(v)} loss points in the last 10%'
    h = len(v) // 2; d = abs(v[h:].mean() - v[:h].mean()) / v.mean(); return d <= tol, f'last-10% minibatch loss: n {len(v)} half-means differ by {d:.4f} (<= {tol})'
if '--selftest' in sys.argv:
    st = 55000; x = np.arange(0, st + 1, 500)
    flat = np.c_[x, 0.05 * (1 + 0.002 * np.sin(x))]; fall = np.c_[x, 0.05 * (1 + 0.8 * np.exp(-x / 8000.0) + 1.0 * (1 - x / st))]; jump = np.c_[x, np.where(x > 0.97 * st, 0.08, 0.05)]
    ok = check_curve(flat, st)[0] and not check_curve(fall, st)[0] and not check_curve(jump, st)[0]
    print('SELFTEST', 'PASS' if ok else 'FAIL', check_curve(flat, st)[1], '|', check_curve(fall, st)[1], '|', check_curve(jump, st)[1]); sys.exit(0 if ok else 1)
out = sys.argv[1]; res = json.load(open(f'{out}/fit_result.json')); st = res['steps']; best = res['best_lambda']; pl = res['per_lambda'][f'{best:g}']
ok1, m1 = check_curve(pl['ho_curve'], st); L = []
for ln in open(f'{out}/progress.txt'):
    m = re.search(rf'PROGRESS lam {best:g} step (\d+)/\d+ loss ([0-9.eE+-]+)', ln)
    if m: L.append((int(m.group(1)), float(m.group(2))))
ok2, m2 = check_loss(L, st)
d = np.load(f'{out}/d_all.npy'); ok3 = bool(np.isfinite(d).all()) and os.path.exists(f'{out}/theta_best.npy') and 'GATE_S3FIT' in open(f'{out}/progress.txt').read()
print(f'GATE_R1FIT best_lambda {best:g} eps_k {res["eps_k"]:.4f}: {m1}; {m2}; d finite + theta_best + GATE_S3FIT line: {ok3}')
ok = ok1 and ok2 and ok3; print('GATE R1FIT', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
