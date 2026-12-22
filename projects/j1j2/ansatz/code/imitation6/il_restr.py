"""il_restr.py RUNDIR [form from env FORM]: S4b 4x4 restricted forms (derived from il_four.py).  Original docstring: il_four.py RUNDIR: the FULL imitation-loop design at exact 4x4 on a fully point-group-projected pair product (16x16 f, 256 params; the 4x4 translations x flip sector, 441 reps, 107 point-group orbits).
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
FORM = os.environ.get('FORM', 'ti')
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


E0 = sec.E0
# ----------------------------------------------------------------------- variational descent to a real optimum
def vdescent2(th, maxit=int(os.environ.get('VMAXIT', '3000'))):
    ridge = float(os.environ.get('VRIDGE', '1e-9')); hist = []; c0 = None; why = 'maxit'
    for it in range(maxit):
        stt = lite(th); Hp = sec.Hv(stt['psi']); E = float(np.sum(n * stt['psi'] * Hp)); S_, c, _, _ = moments(th, stt, [Hp]); c = c[0]; cn = float(np.linalg.norm(c)); c0 = cn if c0 is None else c0
        hist.append((site(E), cn))
        if it % 25 == 0: log('vdescent', it, site(E), cn, 'ridge', ridge)
        if cn < 1e-6 * c0: why = 'grad<1e-6*start'; break
        if len(hist) > 20 and abs(hist[-1][0] - hist[-21][0]) < 1e-10: why = '|dE|<1e-10 over 20 steps'; break
        done = False
        while ridge <= 1.0:
            x, mu, _ = F.ridge_solve(S_, c, ridge); dd = -x; fun = lambda t: evar_of(raw_of(th + t * dd))
            ts = [0.0]; Es = [E]; t = float(os.environ.get('VT0', '1e-4'))
            for k in range(70):
                ts.append(t); Es.append(fun(t))
                if len(Es) > 2 and Es[-1] > Es[-2]: break
                t *= 2
            i = int(np.argmin(Es))
            if i == 0: ridge *= 10; continue
            lo = ts[i - 1]; hi = ts[min(i + 1, len(ts) - 1)]; r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-13)); tb = r.x if r.fun < Es[i] else ts[i]
            th = th + tb * dd; done = True; ridge = max(ridge * 0.3, float(os.environ.get('VRIDGE', '1e-9'))); break
        if not done: why = 'line search failed at ridge 1'; break
    stt = lite(th); Hp = sec.Hv(stt['psi']); E = float(np.sum(n * stt['psi'] * Hp)); S_, c, _, _ = moments(th, stt, [Hp]); c = c[0]
    return th, dict(iterations=len(hist), stop=why, grad_c_norm2=float(np.linalg.norm(c)), grad_c0=c0, grad_ratio=float(np.linalg.norm(c) / c0), last20_dE=abs(hist[-1][0] - hist[max(0, len(hist) - 21)][0]), E_var_site=site(E))

def full_state(f, x0=None): return ctx.state(fof(f), x0phi=x0)
def efn_above(st_): return site(st_['E_FN'])
def Sinv(S_, c, eps=1e-8): return Sinv_norm(S_, c, eps)

def refit(f, t, maxit=int(os.environ.get('REFIT_MAXIT', '60')), tol_c=3e-8):
    """maximum-overlap refit to target t: Levenberg-Marquardt on the Gauss-Newton step (ridge eps*mu: x0.3 on success, x10 on failure); stops at |c| < tol_c, a stalled overlap deficit, or maxit."""
    raw = raw_of(f); eps = 1e-6; its = 0; hist = []
    for it in range(maxit):
        stt = lite(f, raw); S_, c, Ov, _ = moments(f, stt, [t]); c = c[0]; ov = float(Ov[0]); cn = float(np.linalg.norm(c)); hist.append(1 - ov)
        if cn < tol_c: break
        if len(hist) > 5 and abs(hist[-6] - hist[-1]) < 1e-3 * hist[-1]: break
        ok = False
        for k in range(10):
            dd, mu, _ = I.gn_dir(S_, c, ov, eps); fn_ = f + dd; rawn = raw_of(fn_); ovn = I.overlap(sec, t, rawn)
            if ovn > ov: ok = True; break
            eps *= 10
        if not ok: break
        f, raw = fn_, rawn; eps = max(eps * 0.3, 1e-12); its += 1
    stt = lite(f, raw); S_, c, Ov, _ = moments(f, stt, [t]); c = c[0]
    return f, dict(overlap=float(Ov[0]), c_norm2=float(np.linalg.norm(c)), iters=its)

def run_G(f, fnref, maxsteps=400):
    """true-slope line steps: d = -(S + 1e-5 mu)^-1 g, g = Hellmann-Feynman gradient of E_FN; exact line search on E_FN.  End: 5 consecutive steps gaining < 1e-4 of fnref, or maxsteps."""
    st_ = full_state(f); hist = [dict(step=0, E_FN_site=efn_above(st_), E_var_site=site(st_['E_var']))]; small = 0; best = (efn_above(st_), f.copy())
    for k in range(1, maxsteps + 1):
        stt = lite(f); g = amp.g_true(st_['psi'], st_['phi']); S_, cc, Ov, _ = moments(f, stt, [g]); c = cc[0]
        dd, mu, _ = F.ridge_solve(S_, c, 1e-5); dd = -dd; E0t = st_['E_FN']; fun = lambda t: full_state(f + t * dd, st_['phi'])['E_FN']
        ts = [0.0]; Es = [E0t]; t = 1e-3
        for j in range(40):
            ts.append(t); Es.append(fun(t))
            if len(Es) > 3 and Es[-1] > Es[-2] and Es[-2] <= Es[-3]: break
            t *= 2
        i = int(np.argmin(Es))
        if i == 0: hist.append(dict(step=k, note='no descent')); break
        lo = ts[i - 1]; hi = ts[min(i + 1, len(ts) - 1)]; r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12 * max(hi, 1e-9))); tb, Eb = (r.x, r.fun) if r.fun < Es[i] else (ts[i], Es[i])
        f = f + tb * dd; st_ = full_state(f, st_['phi']); gain = (E0t - Eb) / N / fnref
        hist.append(dict(step=k, t=tb, E_FN_site=efn_above(st_), E_var_site=site(st_['E_var']), gain_over_fnref=gain))
        if efn_above(st_) < best[0]: best = (efn_above(st_), f.copy())
        if k % 10 == 0: log('G', k, efn_above(st_), site(st_['E_var']), gain)
        small = small + 1 if gain < 1e-4 else 0
        if small >= 5: break
    st_ = full_state(best[1]); return best[1], dict(hist=hist, steps=len(hist) - 1, E_FN_site=efn_above(st_), E_var_site=site(st_['E_var']))

def run_F(f, fnref, tag, maxrounds=2000):
    """ARM F: target phi, refit to convergence each round; rest = |dE_FN| < 1e-4 fnref for 50 consecutive rounds."""
    st_ = full_state(f); rows = []; run_ = 0; rest = None
    for k in range(maxrounds + 1):
        tF = I.target_F(sec, st_); stt = lite(f); S_, cc, Ov, _ = moments(f, stt, [tF]); cF = cc[0]
        row = dict(round=k, E_var_site=site(st_['E_var']), E_FN_site=efn_above(st_), cov_norm2=float(np.linalg.norm(cF)), ov_state_phi=float(Ov[0]))
        if rows: row['dE_over_fnref'] = (row['E_FN_site'] - rows[-1]['E_FN_site']) / fnref; run_ = run_ + 1 if abs(row['dE_over_fnref']) < 1e-4 else 0
        rows.append(row)
        if k % 100 == 0: log('F', tag, k, row['E_var_site'], row['E_FN_site'], row['cov_norm2'])
        if run_ >= 50: rest = k; break
        if k == maxrounds: break
        f, info = refit(f, tF); row['refit_iters'] = info['iters']; st_ = full_state(f, st_['phi'])
    return f, dict(rows=rows, rest_round=rest, E_var_site=rows[-1]['E_var_site'], E_FN_site=rows[-1]['E_FN_site'])

# ----------------------------------------------------------------------- pipeline
th1, info = vdescent2(th_init); st1 = full_state(th1); fn1 = efn_above(st1)
res['s1'] = dict(info, E_FN_site=fn1, ratio_EFN_over_Evar=fn1 / site(st1['E_var']), min_abs_psi=float(np.abs(st1['psi']).min()), n_zero_psi=int((np.abs(st1['psi']) < 1e-12).sum())); save(); log('s1', res['s1'])
np.save(f'{RUN}/th_s1.npy', th1)
if fn1 < 1e-6: res['verdict'] = 'form holds the ground state (E_FN - E0 < 1e-6 per site): no arms'; save(); log('DONE', res['verdict']); sys.exit(0)
# broken: F round 1 with phi/psi permuted within |psi|^2 deciles
tF = I.target_F(sec, st1); fT, _ = refit(th1, tF); trueF = (efn_above(full_state(fT, st1['phi'])) - fn1) / fn1; out = []
for seed in range(10):
    tp = I.target_perm(sec, st1, ids, None, pidx, seed=seed); fb, inf_ = refit(th1, tp); out.append(dict(seed=seed, dE_FN_over_fnerr=(efn_above(full_state(fb, st1['phi'])) - fn1) / fn1, ov_perm_vs_phi=float(np.sum(n * tp * tF))))
res['broken'] = dict(true_F_round1=trueF, perm=out, min_dE=min(o['dE_FN_over_fnerr'] for o in out), line=-0.03, passes=bool(min(o['dE_FN_over_fnerr'] for o in out) > -0.03)); save(); log('broken', res['broken']['true_F_round1'], res['broken']['min_dE'])
thG, G = run_G(th1, fn1); res['G'] = dict(G, headroom=(fn1 - G['E_FN_site']) / fn1); res['G'].pop('hist'); res['G_hist'] = G['hist']; np.save(f'{RUN}/th_G.npy', thG); save(); log('G end', res['G'])
thF1, F1 = run_F(th1, fn1, 'from_s1'); res['F_from_s1'] = dict(rest_round=F1['rest_round'], E_var_site=F1['E_var_site'], E_FN_site=F1['E_FN_site'], rest_rel=(F1['E_FN_site'] - fn1) / fn1); res['F_from_s1_rows'] = F1['rows']; save(); log('F s1 end', res['F_from_s1'])
thF2, F2 = run_F(thG, fn1, 'from_G'); res['F_from_G'] = dict(rest_round=F2['rest_round'], E_var_site=F2['E_var_site'], E_FN_site=F2['E_FN_site'], rest_rel=(F2['E_FN_site'] - fn1) / fn1); res['F_from_G_rows'] = F2['rows']; save(); log('F G end', res['F_from_G'])
res['time_s'] = time.time() - T0; save(); log('RESTR DONE')
