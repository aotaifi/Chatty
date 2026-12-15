"""fg_vcos.py STATE OUT RUNDIR: FN natural direction d_F = S^-1 g_F vs variational natural direction d_V = S^-1 g_V, from the stored moments only (no new pass).
g_F = <O G> (column G of sOF). g_V is parallel to Cov(O, E_L): the stored column wL = (1+beta E_L)/(1+beta E) has Cov(O,wL) = -lam*Cov(O,E_L), lam>0 (fixed by E_var falling along d_L, solve/eval json),
so g_V direction = -Cov(O,wL). Only the direction of g_V enters (cosine, 1-cos^2, gain ratios per unit S-norm and absolute with d_V scaled out).
Quantities (S metric, ridge eps*mu_max): cos, share left 1-cos^2, first-order FN gain along residual r = d_F - (d_F.S.d_V/d_V.S.d_V) d_V:  g_F.r / g_F.d_F  (=1-cos^2),  and per unit S-norm  sqrt(1-cos^2).
Each of: full sample, half 0, half 1 (own S), cross (g from one half, S and g_V from the other)."""
import sys, json
import numpy as np
STATE, OUT, RUNDIR = sys.argv[1:4]
sm = np.load(f'{OUT}/samples_{STATE}.npz'); names = [str(x) for x in sm['names']]; Fbar = sm['Fbar']; ig = names.index('G'); iw = names.index('wL')
acc = [np.load(f'{OUT}/acc_{STATE}_h{h}.npz') for h in (0, 1)]
def mom(parts):
    sr = sum(float(a['sr']) for a in parts); sO = sum(a['sO'] for a in parts); sOO = sum(a['sOO'] for a in parts); sOF = sum(a['sOF'] for a in parts)
    Ob = sO / sr; S = sOO / sr - np.outer(Ob, Ob); S = .5 * (S + S.T); B = sOF / sr - np.outer(Ob, Fbar); return S, B[:, ig], -B[:, iw]
def calc(S, gF, gV, eps):
    ev, V = np.linalg.eigh(S); ev = np.maximum(ev, 0); mu = ev[-1]; Si = lambda v: V @ ((V.T @ v) / (ev + eps * mu))
    dF = Si(gF); dV = Si(gV); a = gF @ dF; b = gV @ dV; c = gF @ dV; cos = c / np.sqrt(a * b); return dict(cos=float(cos), share_left=float(1 - cos ** 2), gain_resid_over_gain_dF=float(1 - cos ** 2), gain_resid_per_unit_S_norm=float(np.sqrt(1 - cos ** 2)), q_F=float(a))
S, gF, gV = mom(acc); S0, gF0, gV0 = mom(acc[:1]); S1, gF1, gV1 = mom(acc[1:]); out = dict(state=STATE, note='gV = -Cov(O,wL) (direction of Cov(O,E_L), sign fixed by descent), halves = interleaved independent halves')
for eps in (1e-5, 1e-6):
    r = dict(full=calc(S, gF, gV, eps), h0=calc(S0, gF0, gV0, eps), h1=calc(S1, gF1, gV1, eps))
    # cross: F from half 0, V from half 1 in the cosine numerator with S of the full sample
    ev, V = np.linalg.eigh(S); ev = np.maximum(ev, 0); mu = ev[-1]; Si = lambda v: V @ ((V.T @ v) / (ev + eps * mu))
    cr = lambda x, y, u, v: float((x @ Si(v)) / np.sqrt((x @ Si(u)) * (y @ Si(y))))
    num = .5 * (gF0 @ Si(gV1) + gF1 @ Si(gV0)); cross = float(num / np.sqrt(.5 * (gF0 @ Si(gF1) + gF1 @ Si(gF0)) * .5 * (gV0 @ Si(gV1) + gV1 @ Si(gV0))))
    r['cross_halves_cos'] = cross; r['cos_half_spread'] = float(abs(r['h0']['cos'] - r['h1']['cos']) / 2); out[f'ridge_{eps:g}'] = r
json.dump(out, open(f'{RUNDIR}/vcos_{STATE}.json', 'w'), indent=1); print(json.dumps(out, indent=1))
