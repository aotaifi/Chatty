"""il_same.py RUNDIR: SW same-walkers check, exact 4x4 sums (design 2026-12-22_imitation_loop_6x6.md section SW).  Pairs (A,B) = (th_s1, th_G) of four_restricted/<dir>.
a_X = |psi_X| normalised, s_X = sign; H_FN[X] = diag d0 + sum_blocked h a_j/a_i, kept off-diagonals: A_X b = Dg b - offdiag_fn(s, b); phi_X = Perron vector (amp.solve);
E_L^X = (A_X a_X)/a_X (mixed local energy, p_X = n a_X phi_X normalised, p_X-average = E_FN[X]);  w = a_B phi_B / (a_A phi_A);  d = (w/<w>_A)(E_L^B - E_FN[B]) - (E_L^A - E_FN[A]).
Energies are sector totals (N=16 sites).  The setup (4x4 tables, make_M) is taken from il_split.py (exec of its head)."""
import os, sys, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'il_split.py')).read(); head = src[:src.index("PART = os.environ")]
os.environ.setdefault('FORM', 'sub4'); exec(compile(head, 'il_split_head', 'exec'))
D = sec.D
BASE = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/four_restricted'
def prep(raw):
    raw = np.asarray(raw); a = np.abs(raw); a = a / np.sqrt(np.sum(n * a * a)); s = np.where(raw >= 0, 1, -1).astype(np.int8); psi = s * a
    E, phi, info = amp.solve(psi, tol=1e-12); phi = phi / np.sqrt(np.sum(n * phi * phi)); a = np.maximum(a, 1e-300)
    Dg = np.empty(D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, sec.d0, Dg); o = np.empty(D); S._offdiag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, o)
    EL = (Dg * a - o) / a
    return dict(a=a, s=s, phi=phi, E=E, EL=EL, p=n * a * phi / np.sum(n * a * phi))
def stats(A, B, label):
    out = dict(label=label); pA, pB = A['p'], B['p']; mw = lambda p, x: float(np.sum(p * x))
    w = B['a'] * B['phi'] / (A['a'] * A['phi']); wm = mw(pA, w); out['mean_w_A'] = wm
    chk = mw(pB, B['EL']); out['check_pB_mean_EL_minus_EFN_B'] = chk - B['E']; out['check_pA_mean_EL_A_minus_EFN_A'] = mw(pA, A['EL']) - A['E']
    est = mw(pA, w * B['EL']) / wm; out['known_Ehat_B_minus_EFN_B'] = est - B['E']
    d = (w / wm) * (B['EL'] - B['E']) - (A['EL'] - A['E']); vd = mw(pA, d * d); vA = mw(pA, (A['EL'] - A['E']) ** 2); vB = mw(pB, (B['EL'] - B['E']) ** 2)
    out.update(Var_A_d=vd, Var_A_ELA=vA, Var_B_ELB=vB, D=B['E'] - A['E'], mean_d_A=mw(pA, d))
    out['R_best'] = float(np.sqrt((vA + vB) / vd)) if vd > 0 else float('inf'); out['D_over_sd_d'] = out['D'] / np.sqrt(vd) if vd > 0 else float('inf')
    dl = np.log(B['a'] / A['a']); out['rms_delta_pA'] = float(np.sqrt(mw(pA, dl ** 2))); out['std_delta_pA'] = float(np.sqrt(mw(pA, (dl - mw(pA, dl)) ** 2)))
    contrib = pA * d * d
    for nm, key in (('top1e-3_by_pA', -pA), ('smallest1pct_aA', A['a'])):
        k = max(1, int(round((1e-3 if nm.startswith('top') else 1e-2) * D))); sel = np.argsort(key, kind='stable')[:k]
        out['share_' + nm] = float(contrib[sel].sum() / vd) if vd > 0 else 0.0; out['n_reps_' + nm] = int(k); out['pA_mass_' + nm] = float(pA[sel].sum())
    out['sign_disagree_pA'] = float(pA[A['s'] != B['s']].sum()); out['sign_disagree_reps'] = int((A['s'] != B['s']).sum())
    # signed-w variant (psi_B phi_B)/(psi_A phi_A): equals s_A s_B w
    ws = w * (A['s'] * B['s']); wsm = mw(pA, ws); ds = (ws / wsm) * (B['EL'] - B['E']) - (A['EL'] - A['E']) if abs(wsm) > 1e-12 else None
    out['signed_w'] = dict(mean_w=wsm, R_best=(float(np.sqrt((vA + vB) / mw(pA, ds * ds))) if mw(pA, ds * ds) > 0 else float('inf')) if ds is not None else None, est_minus_EFN_B=(mw(pA, ws * B['EL']) / wsm - B['E']) if ds is not None else None)
    # broken: w -> (psi_B/psi_A)^2 (signed psi cancels in the square)
    wb = (B['a'] / A['a']) ** 2; est_b = mw(pA, wb * B['EL']) / mw(pA, wb); out['broken_D_hat'] = est_b - A['E']; out['broken_rel_miss'] = abs((est_b - A['E']) - out['D']) / abs(out['D']) if out['D'] != 0 else None
    return out
res = {}
def put(r): res[r['label']] = r; json.dump(res, open(RUN + '/results_same.json', 'w'), indent=1, default=float); print(r['label'], {k: r[k] for k in ('R_best', 'D_over_sd_d', 'rms_delta_pA', 'share_top1e-3_by_pA', 'share_smallest1pct_aA', 'sign_disagree_pA', 'broken_rel_miss', 'known_Ehat_B_minus_EFN_B')}, flush=True)
# known cases on the sub4 s1 state
Mf = make_M('sub4'); th = np.load(f'{BASE}/sub4/th_s1.npy'); raw = ctx.psi_raw((Mf @ th).reshape(N, N)); A = prep(raw)
put(stats(A, prep(raw), 'known_B_equals_A')); put(stats(A, prep(3.7 * raw), 'known_B_equals_cA'))
for lab, form, d_ in (('sub4', 'sub4', 'sub4'), ('sub2_seed7', 'sub2', 'sub2'), ('sub2_seed11', 'sub2', 'sub2_seed11'), ('tic4', 'tic4', 'tic4')):
    Mf = make_M(form); rA = ctx.psi_raw((Mf @ np.load(f'{BASE}/{d_}/th_s1.npy')).reshape(N, N)); rB = ctx.psi_raw((Mf @ np.load(f'{BASE}/{d_}/th_G.npy')).reshape(N, N)); put(stats(prep(rA), prep(rB), lab))
print('SAME DONE')
