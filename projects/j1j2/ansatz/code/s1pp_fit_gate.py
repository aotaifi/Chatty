"""s1pp_fit_gate.py RUNDIR : structural gate of the S1_PP fit (json/numpy only).  PASS = done true, steps == spec max_steps, no 'stop', theta_tail.npy present (sha printed), acceptance >= 0.5.
The batch held-out loss is NOT a criterion (R1' lesson, PLAN_pfaffian 'GATE REPLACED': one decade -9 row carried 80% of it); the S1_PP verdict is the grade, q_PP.  Prints flatness and the curve ends as information."""
import sys, json, os, hashlib
import numpy as np
R = sys.argv[1]; F = f'{R}/round_1/pool_fit.json'; out = []
try:
    d = json.load(open(F)); f = d.get('fit', {}); sp = d['spec']; cv = f.get('curve', [])
    th = f'{R}/round_1/theta_tail.npy'; tail = os.path.exists(th); sh = hashlib.sha256(open(th, 'rb').read()).hexdigest()[:12] if tail else None
    last = [c['L_ho'] for c in cv if c['step'] >= f.get('steps', 0) - 300]; flat = (max(last) - min(last)) / max(np.mean(last), 1e-300) if last else float('nan')
    ok = bool(d.get('done')) and f.get('steps') == sp['max_steps'] and not d.get('stop') and tail and (f.get('acceptance_all') or 0) >= 0.5
    print(f'S1PP_FIT_GATE {"PASS" if ok else "FAIL"} done={d.get("done")} steps={f.get("steps")}/{sp["max_steps"]} stop={d.get("stop")} theta_tail={sh} acceptance={f.get("acceptance_all")} '
          f's_per_step={f.get("median_sec_per_step")} fit_sec={f.get("fit_sec")} L_ho_batch step0={cv[0]["L_ho"]:.4e} final={f.get("L_ho_final")} last300_range_rel={flat:.3f} (information only)')
    sys.exit(0 if ok else 1)
except Exception as e:
    print(f'S1PP_FIT_GATE FAIL {type(e).__name__} {e}'); sys.exit(2)
