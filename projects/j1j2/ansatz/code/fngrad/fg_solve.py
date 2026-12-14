"""fg_solve.py STATE OUT RUNDIR [EPS_RIDGE]: from the accumulated moments (fg_acc.py) and the exact tables (tables_STATE.json):
 (1) q_g = g_th^T S^-1 g_th / <G^2> against the ridge (plain, and half-sample cross estimate that removes the noise bias), full tangent space and the PP / RBM blocks separately
 (2) the natural-gradient direction -S^-1 g_th: predicted first-order slope, step sizes for the exact line
 (3) design directions d = S^-1 Cov(O, w), w in {L, J1, J13, P}: g_th.d, cosine with -S^-1 g_th in the S metric, step scaling
 (4) parameter-space cosine of the model gradients g~_th = <O G_model> with g_th in the S^-1 metric
Writes RUNDIR/solve_STATE.json and OUT/dirs_STATE.npz (unit directions in real-parameter order f | Re W | Im W | Re b | Im b, S-norm 1)."""
import os, sys, json
import numpy as np
STATE, OUT, RUNDIR = sys.argv[1:4]; EPSR = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
tb = json.load(open(f'{RUNDIR}/tables_{STATE}.json')); G2 = tb['G2_born']
sm = np.load(f'{OUT}/samples_{STATE}.npz'); names = [str(x) for x in sm['names']]; Fbar = sm['Fbar']
acc = [np.load(f'{OUT}/acc_{STATE}_h{h}.npz') for h in (0, 1)]
def moments(parts):
    sr = sum(float(a['sr']) for a in parts); sO = sum(a['sO'] for a in parts); sOO = sum(a['sOO'] for a in parts); sOF = sum(a['sOF'] for a in parts)
    Ob = sO / sr; S = sOO / sr - np.outer(Ob, Ob); S = 0.5 * (S + S.T); B = sOF / sr - np.outer(Ob, Fbar); return S, B
S, B = moments(acc); S0, B0 = moments(acc[:1]); S1, B1 = moments(acc[1:]); P = S.shape[0]
ev, V = np.linalg.eigh(S); ev = np.maximum(ev, 0); mu = ev[-1]
ig = names.index('G'); g = B[:, ig]; g0 = B0[:, ig]; g1 = B1[:, ig]
out = dict(state=STATE, P=P, G2_born=G2, S_eig_max=float(mu), S_eig_min=float(ev[0]), n_eig_below=dict((f'{e:g}', int(np.sum(ev < e * mu))) for e in (1e-12, 1e-9, 1e-6, 1e-4)), sample_N=tb['sample']['N'], ess=tb['sample']['ess'])
def qg(gv, gw, mask=None, eps=EPSR):
    """gv^T (S + eps mu I)^-1 gw / G2 restricted to a block"""
    if mask is None: Vk = V; evk = ev
    else:
        Sb = S[np.ix_(mask, mask)]; evk, Vk = np.linalg.eigh(Sb); evk = np.maximum(evk, 0); gv = gv[mask]; gw = gw[mask]
    muk = evk[-1] if mask is not None else mu
    return float(np.sum((Vk.T @ gv) * (Vk.T @ gw) / (evk + eps * muk)) / G2)
curve = {}
for eps in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
    curve[f'{eps:g}'] = dict(q_full=qg(g, g, None, eps), q_cross=qg(g0, g1, None, eps), q_half0=qg(g0, g0, None, eps), q_half1=qg(g1, g1, None, eps))
out['q_g_vs_ridge'] = curve
blocks = {'PP': np.arange(P) < 1296, 'RBM': np.arange(P) >= 1296} if P == 2480 else {'half1': np.arange(P) < P // 2, 'half2': np.arange(P) >= P // 2}
out['q_g_blocks'] = {b: {f'{eps:g}': dict(q=qg(g, g, m, eps), q_cross=qg(g0, g1, m, eps)) for eps in (1e-8, 1e-6, 1e-4)} for b, m in blocks.items()}
out['ridge_primary'] = EPSR
Sinv = lambda v, eps=EPSR: V @ ((V.T @ v) / (ev + eps * mu))
sg = Sinv(g); Gam = float(g @ sg); out['Gamma_gSinvg'] = Gam; out['q_g_primary'] = Gam / G2; out['norm_g_theta'] = float(np.linalg.norm(g))
out['line'] = dict(direction='-S^-1 g_theta', slope_per_unit_eta=-Gam, rms_step_per_unit_eta=float(np.sqrt(Gam)), note='theta(eta) = theta - eta S^-1 g; Delta ln psi rms (Born) = eta sqrt(Gam)')
dirs = {'nat': -sg / np.sqrt(sg @ S @ sg)}
design = {}
for key, nm in (('L', 'wL'), ('J1', 'wJ1'), ('J13', 'wJ13'), ('P', 'wP')):
    b = B[:, names.index(nm)]; d = Sinv(b); dS = float(np.sqrt(d @ S @ d)); gd = float(g @ d)
    cosS = float(-gd / (np.sqrt(b @ d) * np.sqrt(Gam))) if dS > 0 else float('nan')
    # noise estimate from halves: same quantities with the two independent halves
    d0 = Sinv(B0[:, names.index(nm)]); d1 = Sinv(B1[:, names.index(nm)]); cross = float(g0 @ d1); cross2 = float(g1 @ d0)
    design[key] = dict(g_theta_dot_d=gd, d_S_norm=dS, cos_with_minus_Sinv_g_in_S=cosS, first_order_dE_FN_per_site_at_rms_step=None, gd_halves_cross=[cross, cross2], gd_halves_self=[float(g0 @ d0), float(g1 @ d1)],
                       b_norm=float(np.linalg.norm(b)), q_in_class_of_w=float(b @ d / max(tb['w_born_std'][key if key in tb['w_born_std'] else 'L'] ** 2, 1e-300)))
    dirs[key] = d / dS
out['design'] = design
# (4) parameter-space cosine of the model gradients
mod = {}
for nm in names:
    if not nm.startswith('GM_'): continue
    gm = B[:, names.index(nm)]; sgm = Sinv(gm)
    mod[nm] = dict(cos_S=float(gm @ sg / np.sqrt((gm @ sgm) * Gam)), cos_euclid=float(gm @ g / np.linalg.norm(gm) / np.linalg.norm(g)), norm_ratio_S=float(np.sqrt((gm @ sgm) / Gam)))
out['model_gradients_param_space'] = mod
for k in dirs: dirs[k] = dirs[k].astype(np.float64)
out['dir_slopes_per_unit_Snorm'] = {k: float(g @ v) for k, v in dirs.items()}; out['dir_slopes_halves'] = {k: [float(g0 @ v), float(g1 @ v)] for k, v in dirs.items()}
np.savez(f'{OUT}/dirs_{STATE}.npz', **dirs); json.dump(out, open(f'{RUNDIR}/solve_{STATE}.json', 'w'), indent=1, default=float)
print(json.dumps({k: out[k] for k in ('P', 'q_g_primary', 'Gamma_gSinvg', 'design')}, default=float)[:3000]); print(json.dumps(curve, default=float)[:2500])
