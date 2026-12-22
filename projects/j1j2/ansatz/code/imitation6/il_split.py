"""il_split.py RUNDIR (env PART=floor|growth): S4c sign floor and growth score at 4x4.  Setup derived from il_restr.py: il_restr.py RUNDIR [form from env FORM]: S4b 4x4 restricted forms (derived from il_four.py).  Original docstring: il_four.py RUNDIR: the FULL imitation-loop design at exact 4x4 on a fully point-group-projected pair product (16x16 f, 256 params; the 4x4 translations x flip sector, 441 reps, 107 point-group orbits).
Starts: s1 = variational optimum (exact natural-gradient descent on E_var with exact line search), s2 = a partially trained iterate of the same descent from the random start (seed 7, 0.35 N(0,1)) when its E_var gap first falls below GAPFAC x the gap of s1.
Known cases: KNOWN1 perfect storing 5 rounds, KNOWN2 finite difference of the refit overlap vs c = Cov(O, phi/psi), BROKEN = ARM F round 1 with phi/psi permuted among reps of one |psi|^2 decile.
Arms H (target sqrt(psi phi)), F (target phi): refit by maximum overlap to convergence (Gauss-Newton with ridge schedule and backtracking) each round, 40 rounds recorded, rest = first round with |dE_FN| < 0.1% of the start's FN error.
ARM G: iterated exact line steps of E_FN along -(S+1e-5 mu)^-1 g (g = Hellmann-Feynman true gradient) from s1, until a step gains < 0.1% of the start's FN error (and continued to 200 steps, recorded separately)."""
import os, sys, json, time, tempfile
import numpy as np
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, fs_lib as F, symk6lib as S, run6
RUN = sys.argv[1]; TASK = os.environ.get('FORM', 'x'); os.makedirs(RUN, exist_ok=True); T0 = time.time(); GAPFAC = float(os.environ.get('GAPFAC', '1.6')); NR = int(os.environ.get('NROUNDS', '40')); RIDGE_G = 1e-5
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS four', *a, flush=True)
d = tempfile.mkdtemp(dir='/dev/shm'); run6.build(4, d + '/dat'); geo, sec, pidx, gs = run6.load(4, d + '/dat'); N = 16
ctx = F.Ctx(geo, sec, pidx, tol=1e-11, log=lambda *a: None); site = ctx.site; amp = ctx.amp; ids, osz = F.orbit_info(pidx); n = sec.n
FORM = os.environ.get('FORM', 'sub4')
def make_M(form):
    """linear map theta -> f (N*N).  full: identity (256 params, represents the 4x4 ground state to 5e-14/site: useless as a test); ti: f[i,j] = g(r_j - r_i) (16); tid4: g(D4 class of r_j - r_i) (6)."""
    L = 4; cls = {}; col = np.zeros(N * N, int)
    def canon(dx, dy):
        dx %= L; dy %= L; best = None
        for (a, b) in ((dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)):
            a %= L; b %= L
            for (c, d_) in ((a, b), (b, a)):
                if best is None or (c, d_) < best: best = (c, d_)
        return best
    if form == 'full': return np.eye(N * N)
    if form in ('sub2', 'sub4', 'sub8'):             # translation invariance only under a sublattice of translations: f_ij = g(sublattice(i), r_j - r_i); sub2 checkerboard (32 params), sub4 = (x%2, y%2) (64), sub8 = (x%4, y%2) (128)
        sl = {'sub2': lambda x, y: (x + y) % 2, 'sub4': lambda x, y: (x % 2, y % 2), 'sub8': lambda x, y: (x % 4, y % 2)}[form]; keep = {}; col = np.full(N * N, -1)
        for i in range(N):
            for j in range(N):
                dx, dy = ((j % L) - (i % L)) % L, ((j // L) - (i // L)) % L
                if (dx, dy) == (0, 0): continue
                col[i * N + j] = keep.setdefault((sl(i % L, i // L), dx, dy), len(keep))
        M = np.zeros((N * N, len(keep))); idx_ = np.flatnonzero(col >= 0); M[idx_, col[idx_]] = 1.0; return M
    if form.startswith('tic'):                       # translation-invariant f_ij = g(r_j - r_i), kept only for min-image distance^2 <= k, (0,0) never used by an up-down pair
        kk = int(form[3:]); keep = {}
        for dx in range(L):
            for dy in range(L):
                d2 = min(dx, L - dx) ** 2 + min(dy, L - dy) ** 2
                if 0 < d2 <= kk: keep[(dx, dy)] = len(keep)
        M = np.zeros((N * N, len(keep)))
        for i in range(N):
            for j in range(N):
                key = ((j % L) - (i % L)) % L, ((j // L) - (i // L)) % L
                if key in keep: M[i * N + j, keep[key]] = 1.0
        return M
    for i in range(N):
        for j in range(N):
            dx, dy = (j % L) - (i % L), (j // L) - (i // L); key = (dx % L, dy % L) if form == 'ti' else canon(dx, dy); col[i * N + j] = cls.setdefault(key, len(cls))
    M = np.zeros((N * N, len(cls))); M[np.arange(N * N), col] = 1.0; return M
rng = np.random.default_rng(int(os.environ.get('SEED', '7')))
if FORM.startswith('rank'):
    RK = int(FORM[4:]); NP = 2 * N * RK; th_init = (0.35 ** 2 / RK) ** 0.25 * rng.standard_normal(NP)        # f = U V^T, rank RK: f entries ~0.35 like the full form's start
    def fof(th): return th[:N * RK].reshape(N, RK) @ th[N * RK:].reshape(N, RK).T
    def jac(th):
        U = th[:N * RK].reshape(N, RK); V = th[N * RK:].reshape(N, RK); J = np.zeros((N * N, NP)); ii, jj, aa = np.meshgrid(np.arange(N), np.arange(N), np.arange(RK), indexing='ij')
        J[(ii * N + jj).ravel(), (ii * RK + aa).ravel()] = V[jj, aa].ravel(); J[(ii * N + jj).ravel(), (N * RK + jj * RK + aa).ravel()] = U[ii, aa].ravel(); return J
else:
    M = make_M(FORM); NP = M.shape[1]; th_init = 0.35 * rng.standard_normal(NP)
    def fof(th): return (M @ th).reshape(N, N)
    def jac(th): return M
ctx.psi_raw(fof(th_init))        # fixes ctx.scale
res = dict(form=FORM, n_params=NP, L=4, n_reps=int(sec.D), n_orbits=int(len(ids)), E0_total=sec.E0, init_seed=int(os.environ.get('SEED', '7')))
def save(): json.dump(res, open(RUN + f'/results_{TASK}.json', 'w'), indent=1, default=float)

def raw_of(th): return ctx.psi_raw(fof(th))
def evar_of(raw):
    psi = raw / np.sqrt(np.sum(n * raw * raw)); return float(np.sum(n * psi * sec.Hv(psi)))
def lite(f, raw=None):
    raw = raw_of(f) if raw is None else raw; sq = float(np.sqrt(np.sum(n * raw * raw))); return dict(psi=raw / sq, sqrt_nrm=sq, raw=raw)
def moments(th, stt, tcols):
    P = I.pass_orb(geo, sec.R, n, ids, osz, fof(th), ctx.scale, stt['sqrt_nrm'], stt['psi'][ids], np.stack([t[ids] for t in tcols], 1)); S_, c, Ov, nr = I.analyse(P)
    J = jac(th); return J.T @ S_ @ J, c @ J, Ov, nr          # derivatives w.r.t. theta: chain rule through the linear map
def Sinv_norm(S_, c, eps=1e-8): return float(np.sqrt(max(c @ F.ridge_solve(S_, c, eps)[0], 0.0)))



from scipy.optimize import minimize
from scipy.linalg import eigh
PART = os.environ.get('PART', 'floor'); E0 = sec.E0; D = sec.D; s_ = 1
def tot_err(E): return E - E0                          # total-energy error (sector sum), N sites
BASE = '/project/theorie/a/A.Otaifi/runs/j1j2/imitation_6x6/four_restricted'

# ================================================================== (1) SIGN FLOOR
def floor_a(psi, signs):
    """lowest Rayleigh quotient over states s*a, a >= 0 (bounded L-BFGS-B), starting from |psi| and from the FN state."""
    def fg(a):
        v = signs * a; Hv = sec.Hv(v); nn = float(np.sum(n * v * v)); E = float(np.sum(n * v * Hv)) / nn
        return E, 2 * n * signs * (Hv - E * v) / nn
    best = None
    for x0 in (np.abs(psi), ctx.amp.solve(psi, tol=1e-12)[1]):
        r = minimize(fg, x0 / np.sqrt(np.sum(n * x0 * x0)), jac=True, method='L-BFGS-B', bounds=[(0, None)] * D, options=dict(maxiter=20000, maxfun=40000, ftol=1e-16, gtol=1e-13, maxcor=30))
        if best is None or r.fun < best[0]: best = (float(r.fun), r.x, int(r.nit))
    return best
def floor_store(psi, signs, maxit=5000):
    """perfect storing in the full space, signs fixed: psi <- s * phi(psi), until the energy stops moving."""
    phi = None; Es = []; v = psi / np.sqrt(np.sum(n * psi * psi))
    for it in range(maxit):
        E, phi, info = amp.solve(v, x0phi=phi, tol=1e-13); Es.append(E)
        v = signs * phi; v = v / np.sqrt(np.sum(n * v * v))
        if it > 5 and abs(Es[-2] - Es[-1]) < 1e-15 * abs(E): break
    return Es[-1], len(Es), Es[0], float(Es[-2] - Es[-1])

if PART == 'floor':
    out = {}
    for tag, form, d in (('sub4', 'sub4', 'sub4'), ('sub2_seed7', 'sub2', 'sub2'), ('sub2_seed11', 'sub2', 'sub2_seed11'), ('tic4', 'tic4', 'tic4')):
        Mf = make_M(form); th = np.load(f'{BASE}/{d}/th_s1.npy'); f = (Mf @ th).reshape(N, N); st_ = ctx.state(f); psi = st_['psi']; sg = np.where(psi >= 0, 1.0, -1.0)
        err = tot_err(st_['E_FN']); Ea, xa, nit = floor_a(psi, sg); Es_, nst, E1, dlast = floor_store(psi, sg)
        out[tag] = dict(E_var_site=site(st_['E_var']), E_FN_site=site(st_['E_FN']), E_floor_constrained_site=site(Ea * 1.0 + 0.0) if False else (Ea - E0) / N, E_floor_storing_site=(Es_ - E0) / N, storing_rounds=nst, storing_last_dE_site=dlast / N,
                        ratio_constrained=(Ea - E0) / err, ratio_storing=(Es_ - E0) / err, route_difference_site=(Ea - Es_) / N, lbfgs_iters=nit, n_zero_amp_constrained=int((xa < 1e-9 * xa.max()).sum()))
        log('floor', tag, out[tag]); json.dump(out, open(RUN + '/results_floor.json', 'w'), indent=1, default=float)
    log('FLOOR DONE'); sys.exit(0)

# ================================================================== (2) GROWTH SCORE
Rcodes = np.ascontiguousarray(np.asarray(sec.R))
def sub_keys(kind):
    sl = {'sub2': lambda x, y: (x + y) % 2, 'sub4': lambda x, y: (x % 2, y % 2), 'sub8': lambda x, y: (x % 4, y % 2)}[kind]; keep = {}; col = np.full(N * N, -1)
    for i in range(N):
        for j in range(N):
            dx, dy = ((j % 4) - (i % 4)) % 4, ((j // 4) - (i // 4)) % 4
            if (dx, dy) == (0, 0): continue
            col[i * N + j] = keep.setdefault((sl(i % 4, i // 4), dx, dy), len(keep))
    M = np.zeros((N * N, len(keep))); ii = np.flatnonzero(col >= 0); M[ii, col[ii]] = 1.0; return M, keep
M4, K4 = sub_keys('sub4'); M8, K8 = sub_keys('sub8'); assert np.array_equal(M4, make_M('sub4')) and np.array_equal(M8, make_M('sub8'))
embed = np.zeros(len(K8), int)
for (s8, dx, dy), k8 in K8.items(): embed[k8] = K4[((s8[0] % 2, s8[1]), dx, dy)]
E48 = np.zeros((len(K8), len(K4))); E48[np.arange(len(K8)), embed] = 1.0        # theta8 = E48 theta4
spin = (((Rcodes[:, None] >> np.arange(N, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float64) * 2 - 1)
def jcols(kind):
    L = 4; cols = []
    X = np.arange(N) % L; Y = np.arange(N) // L
    def shifted(dx, dy): return (X + dx) % L + L * ((Y + dy) % L)
    if kind == 'Jall':
        return np.stack([spin[:, i] * spin[:, j] for i in range(N) for j in range(i + 1, N)], 1)
    seen = {}
    for dx in range(L):
        for dy in range(L):
            if (dx, dy) == (0, 0): continue
            if kind == 'J9': key = min((dx, dy), ((-dx) % L, (-dy) % L))
            else:
                key = None
                for (a, b) in ((dx, dy), (-dx, dy), (dx, -dy), (-dx, -dy)):
                    for (c, d_) in ((a % L, b % L), (b % L, a % L)):
                        if key is None or (c, d_) < key: key = (c, d_)
            seen.setdefault(key, []).append((dx, dy))
    for key, ds in seen.items(): cols.append(sum((spin * spin[:, shifted(dx, dy)]).sum(1) for dx, dy in ds))
    return np.stack(cols, 1)

class Model:
    def __init__(self, name, kind):
        self.name = name; self.kind = kind
        if kind == 'sub8': self.M = M8; self.C = None
        elif kind == 'sub4': self.M = M4; self.C = None
        else: self.M = M4; self.C = jcols(kind)
        self.NF = self.M.shape[1]; self.NP = self.NF + (0 if self.C is None else self.C.shape[1])
    def raw_jac(self, th):
        f = (self.M @ th[:self.NF]).reshape(N, N); psi, Dp = F.dpsi_chunk(geo, Rcodes, f, ctx.scale); J = Dp @ self.M
        if self.C is None: return psi, J
        w = np.exp(self.C @ th[self.NF:]); raw = psi * w
        return raw, np.hstack([w[:, None] * J, raw[:, None] * self.C])
    def raw(self, th):
        raw = ctx.psi_raw((self.M @ th[:self.NF]).reshape(N, N))
        return raw if self.C is None else raw * np.exp(self.C @ th[self.NF:])
    def start(self, th4):
        return E48 @ th4 if self.kind == 'sub8' else (th4.copy() if self.C is None else np.concatenate([th4, np.zeros(self.C.shape[1])]))

def amp_of(raw): a = np.abs(raw); a = a / np.sqrt(np.sum(n * a * a)); return np.maximum(a, 1e-15)
def Mval(raw, b, s0):
    a = amp_of(raw); Dg = np.empty(D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s0, a, sec.d0, Dg); return float(np.sum(n * b * b * (Dg - sec.d0)))
def Etrial(raw, b, s0):
    """<b|H_FN[s0, a(raw)]|b> / <b|b> (total energy)."""
    a = amp_of(raw); Dg = np.empty(D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s0, a, sec.d0, Dg); y = sec.sq * b; x = b; o = np.empty(D); S._offdiag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s0, x, o)
    Ay = Dg * y - sec.sq * o; return float(y @ Ay) / float(y @ y)
def Mgrad(raw, J, b, s0):
    """dM/dtheta at fixed b and fixed signs s0: sum_u n_u dM/da_u * da_u/dtheta, da/dtheta = sign(raw) J / |raw|_n ; dM/da_u = g_true(s0 a, b) * s0."""
    nrm = float(np.sqrt(np.sum(n * raw * raw))); a = amp_of(raw); g = amp.g_true(s0 * a, b) * s0; sth = np.where(raw >= 0, 1.0, -1.0)
    return (n * g * sth) @ J / nrm
def metric(raw, J):
    nrm = float(np.sqrt(np.sum(n * raw * raw))); ph = raw / nrm; Dh = J / nrm; Ob = Dh.T @ (n * ph); S_ = Dh.T @ (n[:, None] * Dh) - np.outer(Ob, Ob); return 0.5 * (S_ + S_.T)

def minimise_Mb(model, th, b, s0, maxit=int(os.environ.get('MMAXIT', '800')), tag=''):
    ridge = 1e-6; hist = []
    raw, J = model.raw_jac(th); M = Mval(raw, b, s0); M_start = M
    for it in range(maxit):
        g = Mgrad(raw, J, b, s0); S_ = metric(raw, J); hist.append(M)
        if it % 25 == 0: log('minM', tag, it, M, float(np.linalg.norm(g)), ridge)
        if len(hist) > 20 and (hist[-21] - hist[-1]) < max(1e-4 * (M_start - M), 1e-13 * abs(M_start)): break
        ok = False
        while ridge <= 1e2:
            x, mu, _ = F.ridge_solve(S_, g, ridge); dd = -x; fun = lambda t: Mval(model.raw(th + t * dd), b, s0)
            ts = [0.0]; Ms = [M]; t = 1e-3
            for k in range(60):
                ts.append(t); Ms.append(fun(t))
                if len(Ms) > 2 and Ms[-1] > Ms[-2]: break
                t *= 2
            i = int(np.argmin(Ms))
            if i == 0: ridge *= 10; continue
            lo = ts[i - 1]; hi = ts[min(i + 1, len(ts) - 1)]; r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12)); tb = r.x if r.fun < Ms[i] else ts[i]
            th = th + tb * dd; raw, J = model.raw_jac(th); M = Mval(raw, b, s0); ridge = max(ridge * 0.3, 1e-9); ok = True; break
        if not ok: break
    return th, M_start, M, len(hist)

def state_of(raw, x0=None):
    psi = raw / np.sqrt(np.sum(n * raw * raw)); E, phi, info = amp.solve(psi, x0phi=x0, tol=1e-12); Ev = amp.evar_EL(psi)[0]; return dict(psi=psi, phi=phi, E_FN=E, E_var=Ev)

th4 = np.load(f'{BASE}/sub4/th_s1.npy'); m4 = Model('sub4', 'sub4'); raw0, _ = m4.raw_jac(th4); chk = float(np.abs(raw0 - ctx.psi_raw((M4 @ th4).reshape(N, N))).max() / np.abs(raw0).max())
st0 = state_of(raw0); s0 = np.where(st0['psi'] >= 0, 1, -1).astype(np.int8); err0 = tot_err(st0['E_FN']); b0 = st0['phi']
res = dict(raw_vs_table_maxrel=chk, sub4=dict(E_var_site=(st0['E_var'] - E0) / N, E_FN_site=(st0['E_FN'] - E0) / N, err_total=err0)); b_n = b0 / np.sqrt(np.sum(n * b0 * b0))
# identities at the start: <b|H_FN[old]|b> = E_FN(old); M and Etrial differences
res['identity_start'] = dict(Etrial_old_minus_EFN=Etrial(raw0, b_n, s0) - st0['E_FN'])
Mfull = Mval(st0['phi'] * s0, b_n, s0); res['M_old'] = Mval(raw0, b_n, s0); res['M_at_a_equal_b'] = Mfull; res['guarantee_max_full_space_over_err'] = (res['M_old'] - Mfull) / err0
def signflip_weight(psi_new, psi_old): return float(np.sum(n * st0['phi'] ** 2 * (np.where(psi_new >= 0, 1, -1) != np.where(psi_old >= 0, 1, -1))))
def candidate(model, th_start, b, s0_, label, st_old):
    th_n, Ms, Me, nit = minimise_Mb(model, th_start, b, s0_); raw_n = model.raw(th_n); G = (Ms - Me) / float(np.sum(n * b * b))
    a_n = amp_of(raw_n); fixed = state_of(s0_ * a_n, st_old['phi']); actual = state_of(raw_n, st_old['phi'])
    Etr_old = Etrial(model.raw(th_start), b, s0_); Etr_new = Etrial(raw_n, b, s0_)
    r = dict(label=label, n_params=model.NP, iters=nit, M_old=Ms, M_min=Me, guarantee_over_err=G / err0, drop_fixed_signs_over_err=(st_old['E_FN'] - fixed['E_FN']) / err0, drop_actual_over_err=(st_old['E_FN'] - actual['E_FN']) / err0,
             drop_ge_guarantee_fixed=bool((st_old['E_FN'] - fixed['E_FN']) / err0 >= G / err0 - 1e-9), identity_Etrial_diff_minus_G=(Etr_old - Etr_new) - G, EFN_old_minus_Etrial_old=st_old['E_FN'] - Etr_old,
             E_var_site_new=(actual['E_var'] - E0) / N, E_FN_site_new=(actual['E_FN'] - E0) / N, signflip_born_weight=signflip_weight(actual['psi'], st_old['psi']))
    return th_n, r, actual

res['candidates'] = {}
for name, kind in (('i_sub8', 'sub8'), ('ii_sub4_J5', 'J5'), ('ii_sub4_J9', 'J9'), ('ii_sub4_Jall120', 'Jall')):
    m = Model(name, kind); th_n, r, _ = candidate(m, m.start(th4), b_n, s0, name, st0); res['candidates'][name] = r; log('cand', name, {k: r[k] for k in ('n_params', 'guarantee_over_err', 'drop_fixed_signs_over_err', 'drop_actual_over_err', 'drop_ge_guarantee_fixed')}); json.dump(res, open(RUN + '/results_growth.json', 'w'), indent=1, default=float)
# broken versions on sub8: b = psi (guarantee must read 0), b = phi with rho permuted within |psi|^2 deciles
m8 = Model('sub8', 'sub8'); res['broken'] = {}
bpsi = st0['psi'] / np.sqrt(np.sum(n * st0['psi'] ** 2)); th_n, r, _ = candidate(m8, m8.start(th4), np.abs(bpsi), s0, 'b=psi', st0); res['broken']['b_equals_psi'] = r; log('broken b=psi', r['guarantee_over_err'], r['drop_fixed_signs_over_err'])
a0 = np.abs(st0['psi']); rho = st0['phi'] / np.maximum(a0, 1e-15); order = np.argsort(a0 ** 2, kind='stable'); edges = np.linspace(0, D, 11).astype(int); outp = []
for seed in range(10):
    rg = np.random.default_rng(seed); rp = rho.copy()
    for k in range(10): blk = order[edges[k]:edges[k + 1]]; rp[blk] = rho[rg.permutation(blk)]
    bp = a0 * rp; bp = bp / np.sqrt(np.sum(n * bp * bp)); th_n, r, _ = candidate(m8, m8.start(th4), bp, s0, f'perm{seed}', st0); outp.append(r)
res['broken']['permuted'] = outp; log('broken perm', [(round(x['guarantee_over_err'], 4), round(x['drop_fixed_signs_over_err'], 4), x['drop_ge_guarantee_fixed']) for x in outp]); json.dump(res, open(RUN + '/results_growth.json', 'w'), indent=1, default=float)
# rounds for (i): re-solve b, minimise again
th = m8.start(th4); st_cur = st0; rows = [dict(round=0, E_var_site=(st0['E_var'] - E0) / N, E_FN_site=(st0['E_FN'] - E0) / N, E_FN_over_err0=1.0)]
for k in range(1, int(os.environ.get('NR', '200')) + 1):
    raw_c, _ = m8.raw_jac(th); s_c = np.where(st_cur['psi'] >= 0, 1, -1).astype(np.int8); b_c = st_cur['phi'] / np.sqrt(np.sum(n * st_cur['phi'] ** 2))
    th, r, st_new = candidate(m8, th, b_c, s_c, f'round{k}', st_cur)
    rows.append(dict(round=k, E_var_site=(st_new['E_var'] - E0) / N, E_FN_site=(st_new['E_FN'] - E0) / N, E_FN_over_err0=(st_new['E_FN'] - E0) / err0, guarantee_over_err0=r['guarantee_over_err'], drop_fixed_over_err0=r['drop_fixed_signs_over_err'], drop_actual_over_err0=r['drop_actual_over_err'], signflip=r['signflip_born_weight']))
    if k % 5 == 0: log('round', k, rows[-1]); res['rounds'] = rows; json.dump(res, open(RUN + '/results_growth.json', 'w'), indent=1, default=float)
    if abs(rows[-1]['E_FN_site'] - rows[-2]['E_FN_site']) * N / err0 < 1e-6 and k > 3: break
    st_cur = st_new
res['rounds'] = rows; res['time_s'] = time.time() - T0; json.dump(res, open(RUN + '/results_growth.json', 'w'), indent=1, default=float); log('GROWTH DONE')
