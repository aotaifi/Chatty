"""lswo2_prep.py: CPU prep of L-SWO round 2 (PLAN_pfaffian.md "L-SWO round 2"); G build and solver verbatim from test_x.py, f_J/line search as lswo_readout.py/test_z.py.
usage: python3 lswo2_prep.py OUTDIR
(original test_x docstring:) pre-registered TEST X (PLAN.md "TEST X"): crossed signs between the label-free loop guide and the competitor G.
CPU numpy, one process; solver = bond_split.build + delta0.efn_vec (as test_z.py / lswo_readout.py).  usage: python3 test_x.py OUTDIR
Loop guide  L = |A_fit| e^{4.0 f_J[A_fit]}, f_J as lswo_readout.py (E' = E_FN[A_fit, s1], s1 blocked bonds), sign s1.
Competitor  G = psi_A (1 + alpha (E_L - E)), psi_A = RBM+PP table A (sym_tables_A.npz), alpha = Ritz one-step Lanczos (lp6x6.py), sign s_G.
Controls: E_FN[s1 |L|] = 8.337569813e-6 (readout.json), E_FN[s_G |G|] = 5.573833233e-6 (lp6x6.json) to 1e-6 rel.
Solves: (a) E_FN[s_G |L|], (b) E_FN[s1 |G|].
"""
import os, sys, json, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
import delta0 as D0M
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
S1 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/s1.npy'
FIT = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_lswo/run/round_1/la_table.npy'
FJ = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_lswo/readout/fJ_fit.npy'
RDJ = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_lswo/readout/readout.json'
SYMA = '/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpTabA_17168764/sym_tables_A.npz'
LPJ = '/scratch/a/A.Otaifi/local_product/stageA/6x6/lp6x6.json'
CSTAR = 4.0
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
RJ = f'{OUT}/prep_result.json'; res = json.load(open(RJ)) if os.path.exists(RJ) else {}
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ, 'w'), indent=1, default=float)
res.update(host=os.uname().nodename, s1=S1, s1_sha256=sha(S1), fit=FIT, fit_sha256=sha(FIT), fJ=FJ, fJ_sha256=sha(FJ), tableA=SYMA, tableA_sha256=sha(SYMA), E0=BS.E0, cstar=CSTAR)
assert res['fit_sha256'].startswith('b65ab273') and res['s1_sha256'].startswith('69adeaca')
assert res['tableA_sha256'] == 'f98ed0fc6981fd82e30e65aa367c3236de750e4076a4d17ae82c2f898ee69801'
RD = json.load(open(RJ if False else RDJ)); LP = json.load(open(LPJ))
REF_L = RD['e_aug_min_site']; REF_G = LP['states']['G']['dEFN']; REF_GV = LP['states']['G']['dEvmc']; REF_AL = LP['states']['G']['alpha']
REF_PSI = LP['psi_check']['ref']; EP = RD['E_FN_fit']['E']
assert RD['cstar'] == CSTAR; EPS_T2 = 8.3376e-6
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
s1 = np.load(S1).astype(np.float64); assert set(np.unique(s1)) <= {-1.0, 1.0}
lF = np.load(FIT).astype(np.float64); assert lF.shape == (D,) and np.isfinite(lF).all()
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); R = 65536
def norm_la(la): la = la - la.max(); return la - 0.5 * np.log((n * np.exp(2 * la)).sum())

# ---- 1. T2 = B_1 e^{4.0 f_J[B_1]} (s1's f_J), normalised, saved
fJs = np.load(FJ).astype(np.float64); assert fJs.shape == (D,) and np.isfinite(fJs).all()
lT2 = norm_la(lF + CSTAR * fJs); np.save(f'{OUT}/target_T2_s1.npy', lT2); res['T2_sha256'] = sha(f'{OUT}/target_T2_s1.npy')
res['T2_norm_check'] = float((n * np.exp(2 * lT2)).sum()); dump()
# ---- G build (verbatim test_x.py)
# ---- competitor G from table A: psi (per-config, sum n psi^2 = 1), E_L by the rep-basis neighbour sum (test_z.py H0, chunked)
z = np.load(SYMA); lP = z['lP'].astype(np.float64); sP = np.where(z['sP'] >= 0, 1.0, -1.0); del z
D0 = np.empty(D)
for i0 in range(0, D, R):
    i1 = min(D, i0 + R); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); D0[i0:i1] = 27.0 - 0.5 * ((t >= 0) * BS.JW[None, :]).sum(1)
def Hv(v):
    out = D0 * v
    for i0 in range(0, D, R):
        i1 = min(D, i0 + R); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
        out[i0:i1] += (valid * BS.HW[None, :] * v[tt]).sum(1)
    return out
ip = lambda a, b: float((n * a * b).sum())
psi = sP * np.exp(lP - lP.max()); psi /= np.sqrt(ip(psi, psi)); Hpsi = Hv(psi); E = ip(psi, Hpsi)
u1 = Hpsi - E * psi; del Hpsi; u2 = Hv(u1) - E * u1; mu2 = ip(u1, u1); mu3 = ip(u1, u2); del u2
alG = (mu3 - np.sqrt(mu3 ** 2 + 4 * mu2 ** 3)) / (2 * mu2 ** 2)
g = psi + alG * u1; del u1
EG = ip(g, Hv(g)) / ip(g, g)
lG = np.log(np.maximum(np.abs(g), 1e-300)); sG = np.where(g >= 0, 1.0, -1.0)
res['G_build'] = dict(psi_dE_site=(E - BS.E0) / BS.NS, psi_ref=REF_PSI, psi_rel=abs((E - BS.E0) / BS.NS - REF_PSI) / REF_PSI,
                      alpha=alG, alpha_ref=REF_AL, alpha_rel=abs(alG - REF_AL) / abs(REF_AL),
                      G_var_dE_site=(EG - BS.E0) / BS.NS, G_var_ref=REF_GV, G_var_rel=abs((EG - BS.E0) / BS.NS - REF_GV) / REF_GV,
                      n_zero_g=int((g == 0).sum()), frac_sG_ne_sP=float((sG != sP).mean())); dump()
log(f'G build: {res["G_build"]}')
del g, psi, lP, sP
np.save(f'{OUT}/s_G.npy', sG.astype(np.int8)); res['sG_sha256'] = sha(f'{OUT}/s_G.npy'); open(f'{OUT}/s_G.npy.sha256', 'w').write(res['sG_sha256'] + '  s_G.npy\n')
dif = sG != s1; res['sG_vs_s1'] = dict(frac_orbits=float(dif.mean()), n_orbits=int(dif.sum()), frac_configs=float((n * dif).sum() / n.sum()), n_orbits_total=D)
w2 = lambda la: (lambda w: w / w.sum())(n * np.exp(2 * (la - la.max())))
res['sG_vs_s1']['weight_T2sq'] = float((w2(lT2) * dif).sum()); res['sG_vs_s1']['weight_B1sq'] = float((w2(lF) * dif).sum()); dump()
log(f'sign mismatch s_G vs s1: {res["sG_vs_s1"]}  sha {res["sG_sha256"]}')
def solve(tag, K, Vm, D0_, la, ref=None):
    if tag in res: return res[tag]
    t = time.time(); r, _ = D0M.efn_vec(K, Vm, D0_, n, la); r['sec'] = time.time() - t
    if ref is not None: r['ref'] = ref; r['rel'] = abs(r['dE_site'] - ref) / ref
    res[tag] = r; dump(); log(f'{tag}: dE_site {r["dE_site"]:.10e} it {r["iters"]} res {r["res"]:.1e} {r["sec"]:.0f}s' + (f' ref {ref:.10e} rel {r["rel"]:.2e}' if ref else ''))
    return r
# ---- sign s1: E_FN[T2, s1]
t = time.time(); K, Vm, D0b = BS.build(n, s1); res['build_s1_sec'] = time.time() - t; log('built K,Vm (s1)')
solve('E_T2_s1', K, Vm, D0b, lT2, EPS_T2)
res['E_T2_s1']['pass_1e-5_rel'] = bool(res['E_T2_s1']['rel'] <= 1e-5); dump()
del K, Vm
# ---- sign s_G
t = time.time(); K, Vm, D0b = BS.build(n, sG); res['build_sG_sec'] = time.time() - t; log('built K,Vm (s_G)')
rB = solve('E_B1_sG', K, Vm, D0b, lF); EPG = rB['E']
solve('E_T2_sG_check', K, Vm, D0b, lT2, 7.39e-6)     # = Test X (a): B_1 e^{4.0 f_J(s1)} under s_G
# f_J^G[B_1]: lswo_readout.py loop, sign switched to s_G, E' = E_FN[B_1, s_G]
fJ = np.empty(D); nbad = 0; dmin = np.inf
for i0 in range(0, D, R):
    i1 = min(D, i0 + R); t_ = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t_ >= 0; tt = np.where(valid, t_, 0)
    ss = sG[i0:i1, None] * sG[tt]; blk = valid & (ss > 0); kpt = valid & (ss < 0)
    ratio = np.exp(np.clip((lF - lF.max())[tt] - (lF - lF.max())[i0:i1, None], -700, 700))
    VA = (blk * BS.HW[None, :] * ratio).sum(1); SK = (kpt * BS.HW[None, :] * ratio).sum(1)
    den = 27.0 - 0.5 * (valid * BS.JW[None, :]).sum(1) + VA - EPG; dmin = min(dmin, float(den.min())); nbad += int((den <= 0).sum() + (SK <= 0).sum())
    with np.errstate(divide='ignore', invalid='ignore'): fJ[i0:i1] = np.log(SK) - np.log(den)
bad = np.nonzero(~np.isfinite(fJ))[0]; res['fJG'] = dict(den_min=dmin, n_bad=nbad, bad_rows=[int(i) for i in bad]); assert len(bad) <= 3 and dmin > 0
fJ[bad] = 0.0; np.save(f'{OUT}/fJ_G.npy', fJ); dump(); log(f'fJ^G[B_1] {res["fJG"]}')
cache = {0.0: rB['dE_site']}; res['scan'] = {'0.0': rB['dE_site']}
def solve_c(c):
    c = round(float(c), 6)
    if c in cache: return cache[c]
    r, _ = D0M.efn_vec(K, Vm, D0b, n, lF + c * fJ); cache[c] = r['dE_site']; res['scan'][str(c)] = r['dE_site']; dump()
    log(f'c={c:.3f} e {r["dE_site"]:.6e} it {r["iters"]} res {r["res"]:.1e}'); return r['dE_site']
for c in (2.0, 3.0, 4.0, 5.0, 6.0): solve_c(c)
for it in range(8):
    b = min(cache, key=cache.get)
    if b >= 6.0: res['status'] = 'MIN AT UPPER EDGE'; break
    if b <= 0.0: res['status'] = 'MIN AT c=0'; break
    cs = sorted(cache); i = cs.index(b); trio = cs[i - 1:i + 2]
    p = np.polyfit(trio, [cache[c] for c in trio], 2)
    if p[0] <= 0: res['status'] = 'NOT CONVEX'; break
    cv = round(float(np.clip(-p[1] / (2 * p[0]), 0, 6)) / 0.1) * 0.1; log(f'iter {it}: trio {trio} vertex-> {cv:.2f}')
    if round(cv, 6) in cache: break
    solve_c(cv)
cG = min(cache, key=cache.get); res['c_G'] = cG; res['e_TG_sG'] = cache[cG]; res.setdefault('status', 'DONE'); dump()
lTG = norm_la(lF + cG * fJ); np.save(f'{OUT}/target_TG_sG.npy', lTG); res['TG_sha256'] = sha(f'{OUT}/target_TG_sG.npy'); res['done'] = True; dump()
log(f'VERDICT PREP: c_G {cG} e(T_G,s_G) {cache[cG]:.6e} E_B1_sG {rB["dE_site"]:.6e} T2@sG {res["E_T2_sG_check"]["dE_site"]:.6e} E_T2_s1 {res["E_T2_s1"]["dE_site"]:.6e} {time.time() - T0:.0f}s')
