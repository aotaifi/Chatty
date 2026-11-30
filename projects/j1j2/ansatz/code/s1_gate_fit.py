"""s1_gate_fit.py FITDIR [BROKEN_FITDIR]: the fit gate = held-out FN-weighted rms of r - c1 (fit_result.json: rms_w_ho), against r = 0 (rms_w of c1 itself) and, if given, the shuffled-input broken arm
(must be >= 3x worse than the true arm, else the fit is not using the inputs). Prints 'GATE_S1 ...'; exit 0 if the fit finished with finite numbers (and the broken arm, if given, is >= 3x worse)."""
import sys, json, numpy as np
a = json.load(open(f'{sys.argv[1]}/fit_result.json')); ok = bool(np.isfinite(a['rms_w_ho']) and a['steps'] > 0)
s = f"GATE_S1 name={a['name']} rms_w_ho={a['rms_w_ho']:.6f} baseline_r0={a['rms_w_ho_baseline_r0']:.6f} ratio={a['ratio']:.4f} rms_w_train={a['rms_w_train']:.6f} steps={a['steps']} ess_ho={a['ess_ho']:.0f}"
if len(sys.argv) > 2:
    b = json.load(open(f'{sys.argv[2]}/fit_result.json')); f = b['rms_w_ho'] / a['rms_w_ho']; s += f" | BROKEN {b['name']} rms_w_ho={b['rms_w_ho']:.6f} ratio_to_baseline={b['ratio']:.4f} broken/true={f:.2f}"; ok = ok and f >= 3.0
print(s + f" {'OK' if ok else 'CHECK'}"); sys.exit(0 if ok else 1)
