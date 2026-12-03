"""s2_check8.py OUTJSON: 8x8 known cases of the round-2 builder front-end (s2_lib.Builder8), 192 random pool rows of the stage-1 targets.
(a) theta = 0 (psi_1 -> B_0, r == 0): builder E_L == stage 1's stored E_L[B_0] (targets/EL.npy, computed by s1_targets from the lemma inputs) to 1e-9.   BROKEN: true theta_1 against the same stored E_L: must differ by O(the net step).
(b) true theta_1: two-swap f64 path (grader's) vs the plain one-swap lemma path (every endpoint its own lemma call): E_L agree to 1e-9.   BROKEN: bc_swap guard-off style break is not needed; the zero-theta vs true difference is the scale.
(b') tolerance 1e-7 relative: only 2 endpoints per walker are audited, the rest carry the two-swap lemma's own ~1e-6 ratio error (stage 1's guard).  (c) builder r_x == the grader's S1Copy evaluator on stage 1's stored inputs to 1e-5; stage 1's r_all.npy differs by up to 1e-2 because the fit ran with TF32 matmuls (INFO)."""
import os, sys, json, numpy as np, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S1L, s2_lib as L
S1 = os.environ.get('S2_STAGE1', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1'); T = f'{S1}/targets'; th1 = f'{S1}/fit_lin_s1/theta_last.npy'
rows = np.sort(np.random.default_rng(3).choice(len(np.load(f'{T}/words.npy', mmap_mode='r')), 192, replace=False))
X = S1L.unpack_words(np.load(f'{T}/words.npy', mmap_mode='r')[rows]).astype(np.int8); ELs = np.load(f'{T}/EL.npy', mmap_mode='r')[rows]; rall = np.load(f'{S1}/fit_lin_s1/r_all.npy', mmap_mode='r')[rows].astype(np.float64)
tz = tempfile.mktemp(suffix='.npy'); np.save(tz, np.zeros(14741, np.float32))
res = {}
def run(theta, **kw):
    B = L.Builder8(theta, **kw); o = []
    for i in range(0, 192, 64): o.append(B.eval_rows(X[i:i + 64]))
    return {k: np.concatenate([q[k] for q in o]) for k in ('EL', 'r_x')}, B.stats()
z, st = run(tz); res['a_zero_theta_vs_stage1_EL'] = dict(max_abs=float(np.max(np.abs(z['EL'] - ELs))), max_r=float(np.max(np.abs(z['r_x']))))
t, st = run(th1); res['a_BROKEN_true_theta_vs_stored_EL_B0'] = dict(max_abs=float(np.max(np.abs(t['EL'] - ELs))), rms=float(np.sqrt(np.mean((t['EL'] - ELs) ** 2))))
res['c_r_x_vs_stage1_r_all_INFO_tf32_fit_value'] = float(np.max(np.abs(t['r_x'] - rall)))
cp = S1L.S1Copy(th1, consts=os.environ.get('G8_CONSTS', S1L.CONSTS)); lr_ = np.load(f'{T}/lr.npy', mmap_mode='r')[rows]; sg_ = np.load(f'{T}/sg.npy', mmap_mode='r')[rows]; res['c_r_x_vs_grader_evaluator_on_stored_inputs'] = float(np.max(np.abs(t['r_x'] - cp.r_from_inputs(X.astype(np.float64), lr_, sg_))))
o1, st1 = run(th1, ratios='oneswap'); res['b_twoswap_vs_oneswap'] = dict(max_abs=float(np.max(np.abs(t['EL'] - o1['EL']))), max_rel=float(np.max(np.abs(t['EL'] - o1['EL']) / np.maximum(1, np.abs(o1['EL'])))))
res['twoswap_stats'] = st
res['PASS'] = bool(res['a_zero_theta_vs_stage1_EL']['max_abs'] <= 1e-9 and res['a_BROKEN_true_theta_vs_stored_EL_B0']['max_abs'] > 1e-3 and res['b_twoswap_vs_oneswap']['max_rel'] <= 1e-7 and res['c_r_x_vs_grader_evaluator_on_stored_inputs'] <= 1e-5)
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1)); print('S2_CHECK8 ' + ('PASS' if res['PASS'] else 'FAIL'))
