#!/usr/bin/env python3
"""k5_prep.py OUT_DIR [--nrows N] [--nsub S]: preparation of the K5 target on the psi_3 Born pool (rnd_r4_c0 + rnd_r4_pool, 49152 rows, bit i of the code = up at site i).
Step 1: t-mode tables for every row: psi, H1 psi, H2 psi, K4 = psi (1 - alpha E4) + alpha H psi (x and neighbours), diag/off split of H K4.  Born (psi_3^2) means -> <H1>, <H2> -> split E_1 + E_2 = E_4 (E_k = E_4 <H_k>/<H>).
Step 2: E_var(K4) with weights u = (K4/psi_3)^2 (ESS reported).
Step 3 (subsample of S rows): u_1, u_2, u_3 = (H - E4)^k psi / psi with u_3 from the neighbours' own tables (psi_3 at three exchanges: 128 table passes per row);
        E_var(T(a)) of T = (c1 + a G)(1 + alpha G) psi, G = H - E4, c1 = 1 + a (E4 - E_T), E_T = E_var(K4), scan s = a/alpha in 0.2..2.0 step 0.05 (the round-4 grid) + parabola at the minimum, paired bootstrap over rows.
Writes OUT/pool_k5.npz (X int8, m, psi, k4, T_a, T_broken, groups, ...) and OUT/choice_k5.json."""
import os, sys, json, time, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import k5lib as K5, jax
R0 = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/'; D = '/scratch/a/A.Otaifi/wsloop_8x8_data/r4fit/'; Kfn = -0.4989409 * 64
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--nrows', type=int, default=0); ap.add_argument('--nsub', type=int, default=1024); ap.add_argument('--wchunk', type=int, default=64); a_ = ap.parse_args()
os.makedirs(a_.out, exist_ok=True); al = -0.184232170203215; E4 = -31.92169
f = np.array(np.load(R0 + 'k4/inputs/psi3_params.npz')['f'], float); f = .5 * (f + f.T) * (1 - np.eye(64))
z0 = np.load(D + 'rnd_r4_c0.npz'); z1 = np.load(D + 'rnd_r4_pool.npz'); words = np.concatenate([z0['rows'], z1['rows']]); gid = np.concatenate([z0['gid'], 10000 + z1['gid']])
if a_.nrows: sel = np.sort(np.random.default_rng(1).choice(len(words), a_.nrows, replace=False)); words, gid = words[sel], gid[sel]
X = ((((words[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8)) * 2 - 1).astype(np.int8); R = len(X); print('device', jax.devices()[0], 'rows', R, 'Sz', set(X.sum(1).tolist()), flush=True)
g = K5.K5Guide(f, 8, 'full', al, al, 0.0, 0.0, mode='t', wchunk=a_.wchunk, gc=8); t0 = time.time()
cols = ['m', 'psi', 'H1', 'H2', 'd1x', 'd2x', 'off1', 'off2', 'sKpsi', 'sKH']; out = {c: np.empty(R) for c in cols}
K = 0.5 * g.JB
for i in range(0, R, 2048):
    P = g.parts(X[i:i + 2048].astype(np.float64)); n = len(P['psi'])
    for c in ('m', 'psi', 'H1', 'H2', 'd1x', 'd2x', 'off1', 'off2'): out[c][i:i + n] = P[c]
    out['sKpsi'][i:i + n] = np.sum(K[None] * P['psi_y'], 1); out['sKH'][i:i + n] = np.sum(K[None] * (P['H1_y'] + P['H2_y']), 1)
    if (i // 2048) % 4 == 0: print(f'rows {i + n}/{R} {time.time() - t0:.0f}s', flush=True)
P_t = time.time() - t0; psi = out['psi']; Hx = out['H1'] + out['H2']; dx = out['d1x'] + out['d2x']
el1 = out['H1'] / psi; el2 = out['H2'] / psi; e1, e2 = el1.mean(), el2.mean(); E1 = E4 * e1 / (e1 + e2); E2 = E4 - E1
k4 = psi * (1 - al * E4) + al * Hx; off = (1 - al * E4) * out['sKpsi'] + al * out['sKH']; HK = dx * k4 + off; elK = HK / k4; u = (k4 / psi) ** 2
ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum() / len(w))
EK4 = float((u * elK).sum() / u.sum()); EL3 = Hx / psi; E3 = float(EL3.mean())
def boot(fn, nb=100, seed=3):
    ug = np.unique(gid); idx = [np.where(gid == q)[0] for q in ug]; rng = np.random.default_rng(seed); return float(np.std([fn(np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))])) for _ in range(nb)]))
res = dict(rows=int(R), alpha=al, E4=E4, e1=float(e1), e2=float(e2), E1=float(E1), E2=float(E2), E_var_psi3=E3, E_var_psi3_err=boot(lambda s: EL3[s].mean()), E_var_K4=EK4, E_var_K4_err=boot(lambda s: (u[s] * elK[s]).sum() / u[s].sum()),
           ess_K4_over_psi3_frac=ess(u), var_EL_psi3=float(EL3.var()), var_EL_K4_born=float((u * (elK - EK4) ** 2).sum() / u.sum()), sec_tables=P_t, mean_ratio_K4_psi3_sq=float(u.mean()))
print(json.dumps(res), flush=True)
# ---- step 3: u_1, u_2, u_3 on a subsample
rng = np.random.default_rng(5); nsub = min(a_.nsub, R); sub = np.sort(rng.choice(R, nsub, replace=False)); U = np.zeros((nsub, 4)); t1 = time.time(); E0 = E4
for r_, i in enumerate(sub):
    x = X[i].astype(np.float64)[None]; Px = g.parts(x); anti = Px['anti'][0]; bi = np.nonzero(anti)[0]
    Y = np.repeat(x, len(bi), 0); Y[np.arange(len(bi)), g.BI[bi]] = x[0, g.BJ[bi]]; Y[np.arange(len(bi)), g.BJ[bi]] = x[0, g.BI[bi]]
    Py = g.parts(Y); ps = Px['psi'][0]; Gpsi = (Px['H1'][0] + Px['H2'][0]) - E0 * ps; Kb = K[bi]
    Gy = (Px['H1_y'][0] + Px['H2_y'][0] - E0 * Px['psi_y'][0])[bi]; dxx = Px['d1x'][0] + Px['d2x'][0]
    G2 = (dxx - E0) * Gpsi + np.sum(Kb * Gy)
    # G^2 psi at y_b: own tables; G^2psi(y)/psi(y) = u2y; then in x's scale: u2y * psi_y_b(x scale)
    Hy_own = Py['H1'] + Py['H2']; Gy_own = Hy_own - E0 * Py['psi']; dyy = Py['d1x'] + Py['d2x']
    Gn = (Py['H1_y'] + Py['H2_y']) - E0 * Py['psi_y']; Gn = Gn * Py['anti']; G2y = (dyy - E0) * Gy_own + np.sum(K[None] * Gn, 1); u2y = G2y / Py['psi']
    G3 = (dxx - E0) * G2 + np.sum(Kb * u2y * Px['psi_y'][0][bi])
    U[r_] = [1.0, Gpsi / ps, G2 / ps, G3 / ps]
    if r_ % 100 == 0: print(f'sub {r_}/{nsub} {time.time() - t1:.0f}s', flush=True)
sec_sub = time.time() - t1; ws = (u[sub] * 0 + 1.0)   # rows are psi_3-Born samples: weight 1 for averages over psi_3^2 of local ratios
def evar(a, ET, idx=None):
    c1 = 1 + a * (E4 - ET); Uu = U if idx is None else U[idx]
    T = c1 * Uu[:, 0] + (c1 * al + a) * Uu[:, 1] + a * al * Uu[:, 2]; GT = c1 * Uu[:, 1] + (c1 * al + a) * Uu[:, 2] + a * al * Uu[:, 3]
    return E4 + (T * GT).sum() / (T * T).sum()
def evarK(idx=None):
    Uu = U if idx is None else U[idx]; T = Uu[:, 0] + al * Uu[:, 1]; GT = Uu[:, 1] + al * Uu[:, 2]; return E4 + (T * GT).sum() / (T * T).sum()
ET = EK4; scales = [round(s, 3) for s in np.arange(0.2, 2.001, 0.05)]; vals = np.array([evar(s * al, ET) for s in scales])
i = min(max(int(np.argmin(vals)), 1), len(scales) - 2); co = np.polyfit(scales[i - 1:i + 2], vals[i - 1:i + 2], 2); s_opt = float(-co[1] / (2 * co[0])) if co[0] > 0 else float(scales[int(np.argmin(vals))])
sg = sub_g = gid[sub]; ug = np.unique(sg); grp = [np.where(sg == q)[0] for q in ug]; rb = np.random.default_rng(9); sbs = []; dgains = []
for _ in range(100):
    idx = np.concatenate([grp[j] for j in rb.integers(0, len(ug), len(ug))]); v = np.array([evar(s * al, ET, idx) for s in scales]); ib = min(max(int(np.argmin(v)), 1), len(scales) - 2); cb = np.polyfit(scales[ib - 1:ib + 2], v[ib - 1:ib + 2], 2)
    sbs.append(-cb[1] / (2 * cb[0]) if cb[0] > 0 else np.nan); dgains.append(evar(s_opt * al, ET, idx) - evarK(idx))
def hb(idx=None):
    Uu = U if idx is None else U[idx]; return [Uu[:, 2].mean() - (Uu[:, 1] ** 2).mean(), Uu[:, 3].mean() - (Uu[:, 1] * Uu[:, 2]).mean()]
hbs = np.array([hb(np.concatenate([grp[j] for j in rb.integers(0, len(ug), len(ug))])) for _ in range(100)])
res['hermiticity_check'] = dict(E_u2_minus_E_u1sq=hb()[0], err2=float(hbs[:, 0].std()), E_u3_minus_E_u1u2=hb()[1], err3=float(hbs[:, 1].std()), note='<psi|G^3|psi> = <G psi|G^2 psi>, <psi|G^2|psi> = <G psi|G psi> under the psi_3^2 average: must vanish within errors (tests the three-exchange u_3)')
a_opt = s_opt * al; Evar_T_sub = evar(a_opt, ET); Evar_K4_sub = evarK()
res.update(nsub=int(nsub), sec_sub=sec_sub, scales=scales, evar_T_scan=vals.tolist(), s_opt=s_opt, s_opt_err=float(np.nanstd(sbs)), a=float(a_opt), a_err=float(np.nanstd(sbs) * abs(al)), E_T_used=float(ET),
           E_var_T_sub=float(Evar_T_sub), E_var_K4_sub=float(Evar_K4_sub), gain_T_minus_K4_sub=float(Evar_T_sub - Evar_K4_sub), gain_err_boot=float(np.std(dgains)), gain_rel_K=float((Evar_T_sub - Evar_K4_sub) / abs(Kfn)),
           gain_rel_K_err=float(np.std(dgains) / abs(Kfn)), moments_u_mean=U.mean(0).tolist(), D_analytic_K4_to_T=None)
c1 = 1 + a_opt * (E4 - ET); Tx = (c1 + a_opt * 0) * k4 + a_opt * (HK - ET * k4) - a_opt * (E4 - ET) * 0   # T = K4 + a (H - ET) K4
Tx = k4 + a_opt * (HK - ET * k4); Tb = k4 + a_opt * (dx * k4 - off - ET * k4)
res['ess_T_over_psi3_frac'] = ess((Tx / psi) ** 2); res['I_K4_to_T_all_rows'] = float(1 - ((u.sum()) ** 0 * np.sum(k4 * Tx / psi ** 2)) ** 2 / (np.sum(k4 ** 2 / psi ** 2) * np.sum(Tx ** 2 / psi ** 2)))
np.savez(a_.out + '/pool_k5.npz', X=X, gid=gid, m=out['m'], psi=psi, k4=k4, T=Tx, Tb=Tb, HK=HK, diagK=dx * k4, offK=off, H1=out['H1'], H2=out['H2'], sub=sub, U=U)
json.dump(res, open(a_.out + '/choice_k5.json', 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k not in ('scales', 'evar_T_scan')}, default=float), flush=True)
