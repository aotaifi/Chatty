"""lkf_astra4.py OUTJSON: 4x4 kept Lanczos factor in Astra's unprojected pair-product setting (docs/theory/astra_lost_part_20261217/lost_part_check.py, imported unchanged:
the projected 4x4 sector is saturated, E_var - E0 ~ 1e-12 per site, so it cannot carry this test).
Reproduces the 98f row (seed 1201, 140-iteration fits), repeats it with converged fits, runs the plain loop (beta = 0) as known case against the stored pp_rounds table,
and a deliberately broken H (exchange sign flipped in the target and the factor; start state and anchor from the correct H).
stored share = 1 - |y_new - t|^2 / |y_old - t|^2 (normalised vectors), as in the table kept_finite_step."""
import sys, json, time, numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/docs/theory/astra_lost_part_20261217')
import lost_part_check as L
from scipy import sparse
OUT = sys.argv[1]; res = {}; T0 = time.time()
s = L.Lattice(4, 4); pp = L.Container(s, 'pp', 0.); z0 = s.start(1201); tr = []
r = L.fit(pp, z0, None, 180, tr); theta = r.x; base = pp.evaluate(theta); anchor = float(base @ (s.H @ base))
res['base'] = dict(dE_site=anchor / s.n - s.e0 / s.n, e0_site=s.e0 / s.n, base_iters=r.nit, expect_evar_site=-0.5241457417958493, evar_site=anchor / s.n)
Hgood = s.H; Hbad = sparse.diags(s.diagonal) - s.off
def loop(kind, cap, tau=0.08, rounds=4, H=None):
    s.H = Hgood if H is None else H
    model = L.Container(s, kind, anchor); z = np.r_[theta, np.zeros(model.npar - s.p)]; y = model.evaluate(z); rows = []
    ev0 = float(y @ (s.H @ y)); rows.append(dict(round=0, evar_site=ev0 / s.n))
    for k in range(1, rounds + 1):
        res_ = s.H @ y - float(y @ (s.H @ y)) * y; target = L.normalize(y - tau * res_); step2 = float(np.sum((target - y) ** 2)); tr = []
        r = L.fit(model, z, target, cap, tr); z = r.x; ynew = model.evaluate(z)
        rows.append(dict(round=k, share=1 - float(r.fun) / step2, fit_loss=float(r.fun), step2=step2, iters=r.nit, grad=float(np.linalg.norm(r.jac)), ok=bool(r.success),
                         evar_site=float(ynew @ (s.H @ ynew)) / s.n, infid_gs=float(1 - (ynew @ s.gs) ** 2), beta=float(z[-1]) if kind == 'lanczos_pp' else 0.0)); y = ynew
    s.H = Hgood; return rows
for name, kind, cap, H in (('kept_cap140', 'lanczos_pp', 140, None), ('kept_cap2000', 'lanczos_pp', 2000, None), ('plain_cap140', 'pp', 140, None), ('plain_cap2000', 'pp', 2000, None), ('kept_cap140_BROKEN_H', 'lanczos_pp', 140, Hbad)):
    res[name] = loop(kind, cap, H=H); print(name, [round(x.get('share', 1), 4) for x in res[name]], [round(x['evar_site'], 6) for x in res[name]], round(time.time() - T0), 's', flush=True)
    json.dump(res, open(OUT, 'w'), indent=1, default=float)
e0 = s.e0 / s.n
for nm in res:
    if nm.startswith('kept') or nm.startswith('plain'):
        res[nm][0]['removed_first_round'] = (res[nm][0]['evar_site'] - res[nm][1]['evar_site']) / (res[nm][0]['evar_site'] - e0)
# Krylov optimum over beta
s.H = Hgood; y0 = base; K = s.H @ y0 - anchor * y0; bb = np.linspace(-0.6, 0, 601); ee = []
for b in bb:
    z = y0 + b * K; ee.append(float(z @ (s.H @ z)) / float(z @ z))
i = int(np.argmin(ee)); res['krylov_opt'] = dict(beta=float(bb[i]), removed=(anchor / s.n - ee[i] / s.n) / (anchor / s.n - e0))
res['core_s'] = time.time() - T0; json.dump(res, open(OUT, 'w'), indent=1, default=float)
