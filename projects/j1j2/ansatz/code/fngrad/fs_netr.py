"""fs_netr.py STATE OUTNET RUNDIR: networks A / PA (fngrad moments, importance sample 3e6): d_F = S^-1 g_F, d_V = S^-1 g_V (g_V = -Cov(O, w_L), direction of 2 Cov(O,E_L)), r = d_F - (d_F.S.d_V / d_V.S.d_V) d_V.
Ridges 1e-5 and 1e-6 (eps mu_max, as fg_solve / fg_vcos).  Writes OUTNET/netdir_STATE.npz (unit S-norm directions: nat_rebuilt = -d_F/|d_F|_S (check vs the stored dirs_STATE.npz 'nat'), rhat_<eps> = -r/|r|_S)
and RUNDIR/netr_STATE.json (S-cosine, ridge-metric cosine, first-order slopes per unit S-norm, comparison with the stored direction)."""
import sys, json, os
import numpy as np
STATE, OUTNET, RUNDIR = sys.argv[1:4]; OUT = '/scratch/a/A.Otaifi/fngrad_data'; os.makedirs(OUTNET, exist_ok=True)
sm = np.load(f'{OUT}/samples_{STATE}.npz'); names = [str(x) for x in sm['names']]; Fbar = sm['Fbar']; ig = names.index('G'); iw = names.index('wL')
acc = [np.load(f'{OUT}/acc_{STATE}_h{h}.npz') for h in (0, 1)]
sr = sum(float(a['sr']) for a in acc); sO = sum(a['sO'] for a in acc); sOO = sum(a['sOO'] for a in acc); sOF = sum(a['sOF'] for a in acc)
Ob = sO / sr; S = sOO / sr - np.outer(Ob, Ob); S = 0.5 * (S + S.T); B = sOF / sr - np.outer(Ob, Fbar); gF = B[:, ig]; gV = -B[:, iw]
ev, V = np.linalg.eigh(S); ev = np.maximum(ev, 0); mu = ev[-1]
stored = np.load(f'{OUT}/dirs_{STATE}.npz')['nat']; res = dict(state=STATE, P=len(gF), sample_sr=sr); out = {}
for eps in (1e-5, 1e-6):
    Si = lambda v: V @ ((V.T @ v) / (ev + eps * mu)); xF = Si(gF); xV = Si(gV)
    aFF = xF @ S @ xF; aVV = xV @ S @ xV; aFV = xF @ S @ xV; c = aFV / aVV; r = xF - c * xV; rn = np.sqrt(r @ S @ r)
    nat = -xF / np.sqrt(aFF); rhat = -r / rn
    res[f'{eps:g}'] = dict(cos_S_dF_dV=float(aFV / np.sqrt(aFF * aVV)), cos_ridge_metric=float((gF @ xV) / np.sqrt((gF @ xF) * (gV @ xV))), share_left=float(1 - (aFV / np.sqrt(aFF * aVV)) ** 2),
                           slope_dF_per_unit_S_norm=float(-np.sqrt(gF @ xF) * np.sqrt(aFF) / np.sqrt(aFF)), slope_r_per_unit_S_norm=float(-(gF @ r) / rn), Gamma_dF=float(gF @ xF),
                           rebuilt_nat_vs_stored_maxabs=float(np.abs(nat - stored).max()) if eps == 1e-5 else None, stored_nat_norm=float(np.linalg.norm(stored)))
    out[f'rhat_{eps:g}'] = rhat; out[f'nat_rebuilt_{eps:g}'] = nat
np.savez(f'{OUTNET}/netdir_{STATE}.npz', **out); json.dump(res, open(f'{RUNDIR}/netr_{STATE}.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
