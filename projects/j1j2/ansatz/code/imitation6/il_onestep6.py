"""il_onestep6.py OUTDIR: one-step target at exact 6x6 (S6 start = /scratch/a/A.Otaifi/fnslope_pp_data f_base / base.npz; lead's ask after item 159).
psi^2 metric over the T x flip sector (weights n psi^2, as il_cand6.py / il_cand6L.py).  Vectors:
  g_E = 2(E_L - E);  g_F = -L_B rho^2/<rho^2> (the walker target of il_cand6L.py MODE=targetcos, stored L_B_rho2.npy);
  h = L_B g_E and broken h_A = L_A g_E, with the production Dirichlet kernel il_growthscore._dirichlet called exactly as in il_cand6.py MODE=B
  (forbidden pairs = s_x s_y = +1 with s = sign of the network psi, a = |psi| normalised, floor 1e-15).
Raw: Gram of [1, g_E, g_F, h, h_A] over all 126M reps.  Projected out of the 1296-direction f tangent as in targetcos: C = Cov(O,O) from the exact Gram
G.npz (cut 1e-10 of the top eigenvalue; 1e-8, 1e-12 alongside), Cov(O,g_E) = 2 Cov(O,E_L) from the Gram r column, Cov(O,g_F) = fs_pass gradient g (as targetcos);
Cov(O,h), Cov(O,h_A) from one pass over the stored per-orbit-rep pairing derivatives T_blk_*.npy (et6b_pass.py, float32, columns [val, Jac(1296)]),
which also re-derives Cov(O,g_E), Cov(O,g_F) and <O> (checks against the Gram / fs moments).  <u_perp, v_perp> = Cov(u,v) - c_u^T C^+ c_v.
Outputs OUTDIR/onestep_target.json; h, h_A kept in /scratch/a/A.Otaifi/onestep_target_data (1 GB each) so a kill loses no L pass."""
import os, sys, json, time, glob
import numpy as np
from concurrent.futures import ThreadPoolExecutor
OUT = os.path.abspath(sys.argv[1]); os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, '..')
for d in ('symK6', 'fngrad', 'exacttables', 'anatomy'): sys.path.insert(0, os.path.join(CODE, d))
sys.path.insert(0, HERE)
T0 = time.time(); NT = int(os.environ.get('NUMBA_NUM_THREADS', '1'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:8.1f}s PROGRESS onestep6', *a, flush=True)
DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; ET = '/scratch/a/A.Otaifi/exact_tables_6x6'; CK = '/scratch/a/A.Otaifi/cand6_data'
HD = os.environ.get('ONESTEP_CK', '/scratch/a/A.Otaifi/onestep_target_data'); os.makedirs(HD, exist_ok=True)
TARGETCOS = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/candidate_pieces_6x6/targetcos/targetcos.json'
CUTS = (1e-8, 1e-10, 1e-12); CUT0 = 1e-10; BUDGET_LB_CORE_H = float(os.environ.get('BUDGET_LB_CORE_H', '4'))

# ---------------------------------------------------------------------------------------------------- production L kernel (as il_cand6.py MODE=B)
os.environ['MODE'] = 'lib'
_argv = sys.argv; sys.argv = [os.path.join(HERE, 'il_growthscore.py'), os.path.join(OUT, 'setup4x4')]
import il_growthscore as G
sys.argv = _argv
import symk6lib as S6
os.environ['MODE'] = 'onestep_target'
n = np.load(f'{DAT}/n.npy').astype(np.float64); indptr = np.load(f'{DAT}/indptr.npy'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); D = len(n)
geo = S6.Geo(6, 0.5); J1h, J2h = 0.5, 0.5 * geo.J2
log('tables', dict(D=D, nnz=int(indptr[-1]), J1h=J1h, J2h=J2h))
z = np.load(f'{FS}/base.npz'); psi_raw = z['psi'].astype(np.float64); phi = z['phi'].astype(np.float64); del z
psi = psi_raw / np.sqrt(np.sum(n * psi_raw * psi_raw)); phi = np.abs(phi); phi /= np.sqrt(np.sum(n * phi * phi))
s = np.where(psi >= 0, 1, -1).astype(np.int8); amin = np.maximum(np.abs(psi), 1e-15)
p = n * psi * psi; p /= p.sum(); rho = phi / amin; del phi; rho2m = float(np.sum(p * rho * rho)); del rho
EL = np.load(f'{FS}/hv.npz')['gm0'].astype(np.float64); EL /= psi; E = float(np.sum(p * EL)); del psi
gE = 2.0 * (EL - E); del EL
gF = -np.asarray(np.load(f'{CK}/L_B_rho2.npy')) / rho2m
log('vectors', dict(E=E, rho2m=rho2m))
timing = {}
def L(u, blocked):
    out = np.empty(D); G._dirichlet(indptr, idx, J1h, J2h, s, amin, np.ascontiguousarray(u, np.float64), blocked, out); return out
def Lck(name, blocked):
    fp = f'{HD}/{name}.npy'
    if not os.path.exists(fp):
        t = time.time(); v = L(gE, blocked); timing[name] = time.time() - t; np.save(fp + '.tmp.npy', v); os.replace(fp + '.tmp.npy', fp); del v
        log(name, f'{timing[name]:.0f} s wall,', f'{timing[name] * NT / 3600:.2f} core-h at {NT} threads')
        if blocked and timing[name] * NT / 3600 > BUDGET_LB_CORE_H: log(f'ABORT: one L pass {timing[name] * NT / 3600:.2f} core-h > {BUDGET_LB_CORE_H} (whole ask would exceed ~10 core-h)'); sys.exit(3)
    return np.asarray(np.load(fp))
h = Lck('h_LB_gE', True); hA = Lck('h_LA_gE', False)
del idx, indptr, s, amin

# ---------------------------------------------------------------------------------------------------- raw Gram over all reps
names = ['1', 'g_E', 'g_F', 'h', 'h_A']; NV = len(names)
M2 = np.zeros((NV, NV)); CH = 1 << 23
for lo in range(0, D, CH):
    hi = min(D, lo + CH); X = np.stack([np.ones(hi - lo), gE[lo:hi], gF[lo:hi], h[lo:hi], hA[lo:hi]], 1); M2 += X.T @ (p[lo:hi, None] * X)
mean = M2[0].copy(); COV = M2 - np.outer(mean, mean)
log('raw gram', dict(mean=mean.tolist(), var=np.diag(COV).tolist()))

# ---------------------------------------------------------------------------------------------------- tangent: Gram (C, Cov(O,g_E)), fs gradient (Cov(O,g_F)), T_blk pass
g = np.load(f'{ET}/G.npz', allow_pickle=True); Gm = g['G']; lay = json.loads(str(g['layout'])); kappa0 = float(g['kappa0'])
gv = lay['val']; gJ = slice(*lay['jac']); r = lay['r']; gvv = Gm[gv, gv]
Om = Gm[gJ, gv] / gvv; COO = Gm[gJ, gJ] / gvv - np.outer(Om, Om); cE_G = 2 * Gm[gJ, r] / gvv
mom = [np.load(f) for f in sorted(glob.glob(f'{FS}/moments_[0-9]*.npz'))]; assert len(mom) == 4; cF_fs = sum(m['g'] for m in mom) / sum(float(m['nrm']) for m in mom)
zi = np.load(f'{ET}/ids.npz'); ids, osz = zi['ids'], zi['osz']; NR = len(ids)
W = n[ids] * osz; val = psi_raw[ids] / kappa0; del psi_raw
V = np.stack([np.ones(NR), gE[ids], gF[ids], h[ids], hA[ids]], 1)                 # A1: constant on point-group orbits
pw = W * val * val; wsum = pw.sum()
M2_orb = V.T @ ((pw / wsum)[:, None] * V)                                          # orbit-rep Gram (check of A1 constancy and weights)
Y = (W * val)[:, None] * V / wsum                                                  # sum_rows Jac_k Y[:, j] = <O_k u_j>_p
del gE, gF, h, hA
blks = sorted(glob.glob(f'{ET}/T_blk_[0-9][0-9][0-9].npy')); assert len(blks) == 82, len(blks)
def blk(fp):
    T = np.load(fp, mmap_mode='r'); assert T.shape == (NR, 16), T.shape; acc = np.zeros((16, NV)); C_ = 1 << 21
    for lo in range(0, NR, C_): acc += np.asarray(T[lo:lo + C_], np.float64).T @ Y[lo:lo + C_]
    return acc
tb = time.time(); A = np.zeros((82 * 16, NV)); done = 0
with ThreadPoolExecutor(int(os.environ.get('TBLK_THREADS', '4'))) as ex:
    for ib, acc in zip(range(82), ex.map(blk, blks)):
        A[ib * 16:(ib + 1) * 16] = acc; done += 1
        if done % 8 == 0: log(f'T_blk {done}/82', f'{time.time() - tb:.0f} s')
timing['T_blk_pass'] = time.time() - tb
val_chk = A[0, 0]                                                                  # <val/val> = 1 if column 0 is val
OmT = A[1:1297, 0]; cT = A[1:1297, 1:] - np.outer(OmT, mean[1:])                  # Cov(O_k, u) for u in g_E, g_F, h, h_A
log('T_blk pass', dict(s=timing['T_blk_pass'], val_col_check=float(val_chk)))
rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
tchk = dict(T_col0_is_val=float(val_chk), Om_T_vs_Gram=rel(OmT, Om), cov_O_gE_T_vs_Gram=rel(cT[:, 0], cE_G), cov_O_gF_T_vs_fs=rel(cT[:, 1], cF_fs),
            orbit_vs_full_gram=float(np.abs(M2_orb - M2).max() / np.abs(M2).max()))
log('tangent checks', tchk)

def proj(c, cut):
    ev, U = np.linalg.eigh(0.5 * (COO + COO.T)); keep = ev > cut * ev[-1]; Uk = U[:, keep]; ek = ev[keep]
    Pc = Uk @ ((Uk.T @ c) / ek[:, None]); return c.T @ Pc, int(keep.sum())
def numbers(Cv):
    """Cv: 5x5 covariance (index 0 = constant, ignored)."""
    e, f_, hh, ha = 1, 2, 3, 4
    cos = lambda i, j: float(Cv[i, j] / np.sqrt(Cv[i, i] * Cv[j, j]))
    def share(cols):
        Mx = Cv[np.ix_(cols, cols)]; cx = Cv[cols, f_]; return float(cx @ np.linalg.solve(Mx, cx) / Cv[f_, f_])
    return dict(cos_gE_h=cos(e, hh), cos_gF_h=cos(f_, hh), cos_gE_gF=cos(e, f_), share_gF_by_gE=share([e]), share_gF_by_gE_h=share([e, hh]),
                cos_gE_hA=cos(e, ha), cos_gF_hA=cos(f_, ha), share_gF_by_gE_hA_broken=share([e, ha]),
                cov_gE_h=float(Cv[e, hh]), cov_gE_hA=float(Cv[e, ha]), var_gE=float(Cv[e, e]), var_gF=float(Cv[f_, f_]), var_h=float(Cv[hh, hh]), var_hA=float(Cv[ha, ha]),
                cov_gE_gF=float(Cv[e, f_]), cov_gF_h=float(Cv[f_, hh]))
raw = numbers(COV)
by_cut = {}
for cut in CUTS:
    out_c = {}
    for tag, cmat in (('main', np.stack([cE_G, cF_fs, cT[:, 2], cT[:, 3]], 1)), ('all_T_blk', cT)):
        Pm, nk = proj(cmat, cut); Cp = COV.copy(); Cp[1:, 1:] -= Pm; out_c[tag] = dict(numbers(Cp), nkeep=nk)
    by_cut[str(cut)] = out_c
P0 = by_cut[str(CUT0)]['main']
tc = json.load(open(TARGETCOS)); tcf = tc['projected']['targetcos']['full']
var_EL = float(COV[1, 1] / 4); gE_LB_gE = float(M2[1, 3])                              # <g_E, L_B g_E>_p (uncentred; L_B 1 = 0)
checks = dict(
    mean_h=dict(value=float(mean[3]), rel_to_sd=float(abs(mean[3]) / np.sqrt(COV[3, 3])), pass_=None),
    gE_h_nonneg={'value': gE_LB_gE, 'pass': bool(gE_LB_gE >= 0)},
    known_case_cos2_proj=dict(value=P0['share_gF_by_gE'], ref=tcf['cos2'], rel=abs(P0['share_gF_by_gE'] / tcf['cos2'] - 1)),
    known_var_w=dict(value=float(COV[2, 2]), ref=tcf['var_w'], rel=abs(COV[2, 2] / tcf['var_w'] - 1)),
    known_var_EL=dict(value=var_EL, ref=tc['F_L_raw']['var'], rel=abs(var_EL / tc['F_L_raw']['var'] - 1)),
    broken_differs=dict(value=P0['share_gF_by_gE_hA_broken'] - P0['share_gF_by_gE_h'], raw=raw['share_gF_by_gE_hA_broken'] - raw['share_gF_by_gE_h']),
    tangent_T_blk=dict(value=tchk))
checks['mean_h']['pass'] = bool(checks['mean_h']['rel_to_sd'] < 1e-8)
checks['known_case_cos2_proj']['pass'] = bool(checks['known_case_cos2_proj']['rel'] < 1e-6)
checks['known_var_w']['pass'] = bool(checks['known_var_w']['rel'] < 1e-10); checks['known_var_EL']['pass'] = bool(checks['known_var_EL']['rel'] < 1e-10)
checks['broken_differs']['pass'] = bool(abs(checks['broken_differs']['value']) > 1e-6)
checks['tangent_T_blk']['pass'] = bool(tchk['Om_T_vs_Gram'] < 1e-5 and tchk['cov_O_gE_T_vs_Gram'] < 1e-4 and tchk['cov_O_gF_T_vs_fs'] < 1e-4 and tchk['orbit_vs_full_gram'] < 1e-8)
for v in checks.values(): v.pop('pass_', None)
res = dict(state='S6 start (fnslope_pp base.npz / f_base.npy)', E=E, rho2m=rho2m, names=names, mean=mean.tolist(), cov_raw=COV.tolist(),
           raw=dict(raw, var_EL=var_EL, gE_LB_gE=gE_LB_gE, gE_LA_gE=float(M2[1, 4])), projected=P0, by_cut=by_cut, cut_used=CUT0,
           known_case_note='targetcos.json full.cos2 = 0.7406 is the PROJECTED (outside the f tangent) cos^2(g_F, g_E); raw value in raw.share_gF_by_gE',
           checks=checks, timing_s=timing, threads=NT, wall_s=time.time() - T0, core_h=(time.time() - T0) * NT / 3600)
json.dump(res, open(os.path.join(OUT, 'onestep_target.json'), 'w'), indent=1, default=float)
log('DONE', json.dumps(dict(raw={k: raw[k] for k in ('cos_gE_h', 'cos_gF_h', 'share_gF_by_gE', 'share_gF_by_gE_h', 'share_gF_by_gE_hA_broken')},
                            proj={k: P0[k] for k in ('cos_gE_h', 'cos_gF_h', 'share_gF_by_gE', 'share_gF_by_gE_h', 'share_gF_by_gE_hA_broken')},
                            var_EL=var_EL, gE_LB_gE=gE_LB_gE, checks={k: v.get('pass') for k, v in checks.items()}), default=float))
