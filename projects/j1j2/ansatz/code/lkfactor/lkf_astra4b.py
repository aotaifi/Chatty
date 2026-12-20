"""lkf_astra4b.py OUT: 4x4 (Astra setting, seed 1201 base) first-round energy removal of the one- and two-strength kept factor (optimum over strengths), broken-H control."""
import sys, json, numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/docs/theory/astra_lost_part_20261217')
import lost_part_check as L
from scipy.optimize import minimize
s = L.Lattice(4, 4); pp = L.Container(s, 'pp', 0.); r = L.fit(pp, s.start(1201), None, 180, []); y = pp.evaluate(r.x)
b1 = [b for b in s.bonds if b[2] >= 1.0]; b2 = [b for b in s.bonds if b[2] < 1.0]
H1 = L.Lattice(4, 4, bonds=b1).H; H2 = L.Lattice(4, 4, bonds=b2).H; Hs = [H1, H2]; res = dict(check_H1_plus_H2=float(abs((H1 + H2 - s.H)).max()))
def study(sign):
    Hm = [h if sign > 0 else (2 * h.diagonal() * 0 + 0) for h in Hs]
    if sign < 0:
        Hm = [2 * __import__('scipy.sparse', fromlist=['x']).diags(h.diagonal()) - h for h in Hs]
    Ht = Hm[0] + Hm[1]; Ea = y @ (Ht @ y); es = [y @ (h @ y) for h in Hm]; k = [h @ y - e * y for h, e in zip(Hm, es)]
    def E(b):
        c = y + b[0] * k[0] + b[1] * k[1]; return float(c @ (Ht @ c) / (c @ c))
    e0 = s.e0
    o = dict(dE_site_plain=(Ea - e0) / 16)
    for tau in (0.04, 0.08, 0.16): o[f'one_tau{tau}'] = (Ea - E([-tau, -tau])) / (Ea - e0)
    t = minimize(E, [-.1, -.1], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-16)); o['two_opt'] = dict(beta=t.x.tolist(), removed=(Ea - t.fun) / (Ea - e0))
    t1 = minimize(lambda b: E([b[0], b[0]]), [-.1], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-16)); o['one_opt'] = dict(beta=float(t1.x[0]), removed=(Ea - t1.fun) / (Ea - e0))
    return o
res['correct_H'] = study(1); res['broken_H'] = study(-1)
json.dump(res, open(sys.argv[1], 'w'), indent=1, default=float); print(json.dumps(res))
