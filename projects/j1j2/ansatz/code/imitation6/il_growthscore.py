"""il_growthscore.py RUNDIR (env MODE=size|known|part1|armC): growth scores at exact 4x4 (design docs/designs/2026-12-23_growth_scores_4x4.md,
theory item 139 of docs/theory/2026-11-26_resting_energy.md).

The 4x4 machinery (sector, sub4/sub8/Jastrow models, trained sub4 start, FN solve, Hellmann-Feynman gradient) is taken from il_split.py
by executing its setup section unchanged (everything before its candidate loop), so no production function is re-implemented here.
New here: the Dirichlet operators L_A / L_B of item 139 on the function-space sector (numba), the candidate directions, scores, line
minimisations, and the arm C conventional descent of sub8.

Conventions (all exact sums over the 441 reps with weights n):
  psi normalised (sum n psi^2 = 1), p = n psi^2, a = |psi|, E_L = (H psi)/psi, phi >= 0 the FN Perron vector (amp.solve), rho = phi / a.
  candidate f_j = d ln psi / d theta along a new-parameter direction, with the sub4 tangent directions projected out in the psi^2 metric,
  centred and scaled to Var_p(f_j) = 1.  Parameter line: theta(t) = theta_start + t * v_j (v_j = new coordinate minus its sub4 regression).
  S_E = 2 Cov_p(f, E_L);  S_O = Cov_p(f, rho)/<rho>_p;  S_F = sum n g_true psi f (Hellmann-Feynman; = -<f, L_B rho^2>/<rho^2>);
  S_J = 2 Cov_p(L_B f, E_L);  broken S_F: L_A in place of L_B.  G_FN, G_var: drop of E_FN, E_var at the exact minimum along the line.
All energies total (sector sums); fractions are of err0 = E_FN(sub4) - E0.
"""
import os, sys, json, time
import numpy as np
from numba import njit, prange
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(sys.argv[1]); os.makedirs(RUN, exist_ok=True); MODE = os.environ.get('MODE', 'part1')
T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:8.1f}s PROGRESS gs', *a, flush=True)

# ------------------------------------------------------------------ addendum part (a) at 6x6 from STORED tables (no new solve): the S6 start state
if MODE == 'regime6':
    DAT = '/scratch/a/A.Otaifi/symK_6x6_data'; z = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/base.npz'); n6 = np.load(f'{DAT}/n.npy').astype(np.float64)
    psi = z['psi']; phi = z['phi']; a = np.abs(psi); a = a / np.sqrt(np.sum(n6 * a * a)); ph = np.abs(phi) / np.sqrt(np.sum(n6 * phi * phi))
    p = n6 * a * a; p /= p.sum(); rho = np.divide(ph, a, out=np.zeros_like(a), where=a > 0); rb = float(np.sum(p * rho)); q = p * rho / rb
    out = dict(state='S6 start = fnslope_pp base (trained 6x6 pair product, E_var 6.302e-5/site, E_FN 4.774e-5/site); /scratch/a/A.Otaifi/fnslope_pp_data/base.npz',
               n_reps=int(len(psi)), keys=list(z.keys()), delta=float(np.sqrt(np.sum(p * (rho - rb) ** 2)) / rb), rho_hat_min=float(rho.min() / rb), rho_hat_max=float(rho.max() / rb),
               share_p_rho_hat_below_half=float(np.sum(p[rho / rb < 0.5])), share_q_rho_hat_below_half=float(np.sum(q[rho / rb < 0.5])),
               share_p_rho_hat_below_0p1=float(np.sum(p[rho / rb < 0.1])), n_psi_zero=int((a == 0).sum()), sign_check_phi_nonneg=bool((phi >= 0).all() or (phi <= 0).all()))
    json.dump(out, open(os.path.join(RUN, 'regime_6x6_start.json'), 'w'), indent=1, default=float); print(out); sys.exit(0)

# ------------------------------------------------------------------ production setup from il_split.py (executed verbatim up to its candidate loop)
os.environ['PART'] = 'growth'; os.environ.setdefault('FORM', 'sub4')
_src = open(os.path.join(HERE, 'il_split.py')).read(); _cut = _src.index("res['candidates'] = {}")
_argv = sys.argv; sys.argv = [os.path.join(HERE, 'il_split.py'), RUN]
P = {'__name__': 'il_split_setup', '__file__': os.path.join(HERE, 'il_split.py')}
exec(compile(_src[:_cut], os.path.join(HERE, 'il_split.py'), 'exec'), P)
sys.argv = _argv
sec, n, amp, Model, st0, err0, th4, E0, N, D, F, E48, state_of = (P[k] for k in ('sec', 'n', 'amp', 'Model', 'st0', 'err0', 'th4', 'E0', 'N', 'D', 'F', 'E48', 'state_of'))
log('setup', dict(raw_vs_table_maxrel=P['res']['raw_vs_table_maxrel'], sub4_E_var_site=P['res']['sub4']['E_var_site'], sub4_E_FN_site=P['res']['sub4']['E_FN_site'], err0=err0))

# ------------------------------------------------------------------ Dirichlet operators of item 139 (function space of the sector)
@njit(parallel=True, cache=True)
def _dirichlet(indptr, idx, J1h, J2h, s, a, u, blocked, out):
    """(L_S u)(x) = sum_{y in S(x)} |H_xy| (a_y/a_x)(u_x - u_y);  S = blocked pairs (s_x s_y = +1) if blocked else allowed pairs (s_x s_y = -1)."""
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if (s[j] == si) == blocked:
                acc += (J2h if (k & 1073741824) else J1h) * a[j] / a[i] * (u[i] - u[j])
        out[i] = acc
def Lop(psi, u, blocked):
    s = np.where(psi >= 0, 1, -1).astype(np.int8); a = np.abs(psi); a = np.maximum(a / np.sqrt(np.sum(n * a * a)), 1e-15); out = np.empty(D)
    _dirichlet(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, np.ascontiguousarray(u, np.float64), blocked, out); return out

# ------------------------------------------------------------------ start state
psi0 = st0['psi']; phi0 = st0['phi']; a0 = np.abs(psi0); p0 = n * psi0 ** 2; p0 = p0 / p0.sum()
E_var0, EL0 = amp.evar_EL(psi0); rho0 = phi0 / np.maximum(a0, 1e-15); EFN0 = st0['E_FN']
gtrue0 = amp.g_true(psi0, phi0)
LBrho2 = Lop(psi0, rho0 ** 2, True); LArho2 = Lop(psi0, rho0 ** 2, False)
ident = dict(
    L_A_rho_minus_EFN_minus_EL_rho_maxrel=float(np.abs(Lop(psi0, rho0, False) - (EFN0 - EL0) * rho0).max() / np.abs(rho0).max()),   # 139a
    gtrue_vs_bond_form_maxrel=float(np.abs(n * gtrue0 * psi0 + p0 * LBrho2 / np.sum(p0 * rho0 ** 2) * 1.0).max() / np.abs(n * gtrue0 * psi0).max()),
    mean_LB_1=float(np.abs(Lop(psi0, np.ones(D), True)).max()), E_var_minus_st0=E_var0 - st0['E_var'])
# note: n g psi = -p L_B rho^2 / <rho^2>_p requires sum n psi^2 = 1 and sum n phi^2 = 1 (both hold); p here is normalised so sum p = 1 = sum n psi^2
log('identities', ident)

def cov(u, v): return float(np.sum(p0 * (u - np.sum(p0 * u)) * (v - np.sum(p0 * v))))

# ------------------------------------------------------------------ candidates
def build_candidates():
    """returns list of dict(family, label, model, th0, v, f) with f = d ln psi/dt along theta0 + t v (centred, Var_p = 1)."""
    m8 = Model('sub8', 'sub8'); th8 = m8.start(th4); raw8, J8 = m8.raw_jac(th8)
    m4 = Model('sub4', 'sub4'); raw4, J4 = m4.raw_jac(th4)
    assert np.abs(raw8 - raw4).max() < 1e-12 * np.abs(raw4).max()
    O4 = J4 / raw4[:, None]; O4c = O4 - p0 @ O4; S44 = O4c.T @ (p0[:, None] * O4c); S44 = 0.5 * (S44 + S44.T)
    w, U = np.linalg.eigh(S44); keep = w > 1e-10 * w.max(); S44pinv = (U[:, keep] / w[keep]) @ U[:, keep].T
    info = dict(sub4_metric_rank=int(keep.sum()), sub4_params=int(len(th4)))
    def project(g):          # g: d ln psi along the raw new coordinate; returns (f_perp centred, x = sub4 regression coefficients, Var before)
        gc = g - np.sum(p0 * g); x = S44pinv @ (O4c.T @ (p0 * gc)); fp = gc - O4c @ x; return fp, x, float(np.sum(p0 * gc * gc))
    cands = []; dropped = {}
    # (i) sub8 beyond sub4: for each sub4 parameter, the difference of its two sub8 copies
    O8 = J8 / raw8[:, None]; pairs = {}
    for k8, k4 in enumerate(P['embed']): pairs.setdefault(int(k4), []).append(k8)
    for k4, (ka, kb) in sorted(pairs.items()):
        e = np.zeros(m8.NP); e[ka] = 0.5; e[kb] = -0.5
        fp, x, v0 = project(O8 @ e); v = e - E48 @ x; cands.append(dict(family='sub8', label=f'sub8_{k4}', model=m8, th0=th8, v=v, f=fp, var_raw=v0))
    # (ii) Jastrow J5 (sub4 x 5 D4-class Jastrow; 65 params in all), (iii) Jall (sub4 x all 120 pair Jastrows; 180 in all)
    for fam, kind in (('J5', 'J5'), ('Jall', 'Jall')):
        m = Model(fam, kind); thm = m.start(th4)
        for j in range(m.C.shape[1]):
            fp, x, v0 = project(m.C[:, j].astype(np.float64)); v = np.zeros(m.NP); v[m.NF + j] = 1.0; v[:m.NF] = -x
            cands.append(dict(family=fam, label=f'{fam}_{j}', model=m, th0=thm, v=v, f=fp, var_raw=v0))
    out = []; info['sub8_zero_tangent'] = {}
    for c in cands:
        var = float(np.sum(p0 * c['f'] ** 2))
        if c['family'] == 'sub8' and c['var_raw'] < 1e-12:      # odd under T(2,0) at the sub4 point: d ln psi = 0 exactly (round-off 1e-19)
            info['sub8_zero_tangent'][c['label']] = c['var_raw']; continue
        if var < 1e-10 * max(c['var_raw'], 1e-300): dropped[c['label']] = var; continue
        sc = 1.0 / np.sqrt(var); c['f'] = c['f'] * sc; c['v'] = c['v'] * sc; c['var_perp_over_raw'] = var / c['var_raw']; out.append(c)
    info['dropped_inside_sub4_span'] = dropped; info['n_per_family'] = {fam: sum(c['family'] == fam for c in out) for fam in ('sub8', 'J5', 'Jall')}
    return out, info

def raw_line(c, t): return c['model'].raw(c['th0'] + t * c['v'])
def EFN_line(c, t):
    raw = raw_line(c, t); psi = raw / np.sqrt(np.sum(n * raw * raw)); return amp.solve(psi, x0phi=phi0, tol=1e-13)[0]
def Evar_line(c, t):
    raw = raw_line(c, t); psi = raw / np.sqrt(np.sum(n * raw * raw)); return float(np.sum(n * psi * sec.Hv(psi)))

def check_tangent(c):
    """d ln raw / dt at t=0 by finite difference vs f (up to the constant): confirms the line's tangent is the candidate f."""
    h = 1e-6; lp = np.log(np.abs(raw_line(c, h))); lm = np.log(np.abs(raw_line(c, -h))); g = (lp - lm) / (2 * h); g -= np.sum(p0 * g)
    return float(np.sqrt(np.sum(p0 * (g - c['f']) ** 2)))

def scores(c):
    f = c['f']; LBf = Lop(psi0, f, True)
    return dict(S_E=2 * cov(f, EL0), S_O=cov(f, rho0) / float(np.sum(p0 * rho0)), S_F=float(np.sum(n * gtrue0 * psi0 * f)),
                S_F_bond=float(-np.sum(p0 * f * LBrho2) / np.sum(p0 * rho0 ** 2)), S_J=2 * cov(LBf, EL0),
                S_F_broken=float(-np.sum(p0 * f * LArho2) / np.sum(p0 * rho0 ** 2)))

def line_min(fun, E0_, slope, t0=1e-3, nmax=60):
    """exact 1-d minimisation: expand by doubling on the descending side (sign from the exact slope; both sides tried if the first gives no
    descent), then bounded Brent on the bracket (xatol 1e-12 relative). Returns (t_min, E_min, n_evals)."""
    best = (0.0, E0_); nev = 0
    sides = [-np.sign(slope) if slope != 0 else 1.0]; sides.append(-sides[0])
    for sd in sides:
        ts = [0.0]; Es = [E0_]; t = t0
        while t > 1e-9 and fun(sd * t) >= E0_: t *= 0.25; nev += 1      # shrink until the first trial point descends
        for k in range(nmax):
            ts.append(sd * t); Es.append(fun(sd * t)); nev += 1
            if Es[-1] > Es[-2]: break
            t *= 2
        i = int(np.argmin(Es))
        if i == 0: continue
        lo, hi = sorted((ts[i - 1], ts[min(i + 1, len(ts) - 1)]))
        r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12 * max(abs(hi), abs(lo), 1e-9))); nev += r.nfev
        tb, Eb = (r.x, r.fun) if r.fun < Es[i] else (ts[i], Es[i])
        if Eb < best[1]: best = (float(tb), float(Eb))
        break
    return best[0], best[1], nev

def gains(c, sc):
    t1, E1, n1 = line_min(lambda t: EFN_line(c, t), EFN0, sc['S_F'])
    t2, E2, n2 = line_min(lambda t: Evar_line(c, t), E_var0, sc['S_E'])
    E_var_at_tFN = Evar_line(c, t1) if t1 != 0 else E_var0; E_FN_at_tvar = EFN_line(c, t2) if t2 != 0 else EFN0
    return dict(G_FN=(EFN0 - E1) / err0, t_FN=t1, G_var=(E_var0 - E2) / err0, t_var=t2, nev_FN=n1, nev_var=n2,
                dEvar_at_tFN=(E_var0 - E_var_at_tFN) / err0, dEFN_at_tvar=(EFN0 - E_FN_at_tvar) / err0)

def fd_slope(c, eps):
    return (EFN_line(c, eps) - EFN_line(c, -eps)) / (2 * eps)

def romberg_slope(c, h0=1.6e-3, K=6):
    """Romberg table of central differences at h0/2^k (k < K), eliminating h^2, h^4, ...; returns the entry with the smallest difference to
    its left neighbour (standard error estimate) and that difference.  Large h keeps the E_FN round-off (~1e-14 total) small against tiny slopes."""
    T = [[fd_slope(c, h0 / 2 ** k)] for k in range(K)]
    for k in range(1, K):
        for j in range(1, k + 1): T[k].append(T[k][j - 1] + (T[k][j - 1] - T[k - 1][j - 1]) / (4 ** j - 1))
    best = min(((abs(T[k][j] - T[k][j - 1]), T[k][j]) for k in range(1, K) for j in range(1, k + 1)), key=lambda x: x[0])
    return best[1], best[0]

def save(name, obj): json.dump(obj, open(os.path.join(RUN, name), 'w'), indent=1, default=float)

# ------------------------------------------------------------------ odd subspace of sub8 at the sub4 point (swap of the two copies = translation T(2,0))
_pairs = {}
for _k8, _k4 in enumerate(P['embed']): _pairs.setdefault(int(_k4), []).append(_k8)
EODD = np.zeros((len(P['embed']), len(_pairs)))
for _c, (_k4, (_a, _b)) in enumerate(sorted(_pairs.items())): EODD[_a, _c] = 1 / np.sqrt(2); EODD[_b, _c] = -1 / np.sqrt(2)
def odd_norm(th8): return float(np.linalg.norm(EODD.T @ th8))
KICK = float(os.environ.get('KICK', '0')); KSEED = int(os.environ.get('KSEED', '1'))
def kick_vec():
    """the same kick for arms C' and W': KICK * unit random vector (seed KSEED) in the odd subspace (0 for the exact symmetric start)."""
    if KICK == 0: return np.zeros(EODD.shape[0])
    r = np.random.default_rng(KSEED).standard_normal(EODD.shape[1]); return KICK * EODD @ (r / np.linalg.norm(r))

# ------------------------------------------------------------------ Part 2 arm C
def arm_C(maxit=300, gtol=1e-8, ridge0=1e-9):
    """conventional energy minimisation of sub8 from trained sub4: natural-gradient step d = -(S + ridge mu)^-1 c (c = Cov(O, E_L),
    grad E_var = 2c), exact line search on E_var (doubling bracket + bounded Brent, as il_restr.vdescent2); ridge x10 on a failed line,
    x0.3 after success, floor ridge0. Records E_var and E_FN per iteration as fractions of err0."""
    m8 = Model('sub8', 'sub8'); th = m8.start(th4) + kick_vec(); phi_prev = phi0; rows = []; ridge = ridge0; why = 'maxit'
    for it in range(maxit + 1):
        t_it = time.time()
        raw, J = m8.raw_jac(th); nrm = float(np.sqrt(np.sum(n * raw * raw))); psi = raw / nrm; Hp = sec.Hv(psi); E = float(np.sum(n * psi * Hp))
        EL = np.divide(Hp, psi, out=np.zeros_like(Hp), where=psi != 0); Dh = J / nrm; Ob = Dh.T @ (n * psi)
        c = Dh.T @ (n * psi * EL) - Ob * E; S_ = P['metric'](raw, J); gnorm = float(np.linalg.norm(2 * c))
        EFN, phi_prev, _ = amp.solve(psi, x0phi=phi_prev, tol=1e-12)
        row = dict(odd_norm=odd_norm(th), it=it, E_var_over_err0=(E - E0) / err0, E_FN_over_err0=(EFN - E0) / err0, E_var_site=(E - E0) / N, E_FN_site=(EFN - E0) / N, grad_norm=gnorm, ridge=ridge)
        if gnorm < gtol: why = 'grad<1e-8'; row['sec'] = time.time() - t_it; rows.append(row); break
        if it == maxit: row['sec'] = time.time() - t_it; rows.append(row); break
        done = False; nev = 0
        while ridge <= 1.0:
            x, mu, _ = F.ridge_solve(S_, c, ridge); dd = -x
            def fun(t):
                r_ = m8.raw(th + t * dd); ps = r_ / np.sqrt(np.sum(n * r_ * r_)); return float(np.sum(n * ps * sec.Hv(ps)))
            ts = [0.0]; Es = [E]; t = 1e-4
            for k in range(70):
                ts.append(t); Es.append(fun(t)); nev += 1
                if len(Es) > 2 and Es[-1] > Es[-2]: break
                t *= 2
            i = int(np.argmin(Es))
            if i == 0: ridge *= 10; continue
            lo = ts[i - 1]; hi = ts[min(i + 1, len(ts) - 1)]; r = minimize_scalar(fun, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-13)); nev += r.nfev
            tb = r.x if r.fun < Es[i] else ts[i]; th = th + tb * dd; done = True; row['t'] = float(tb); ridge = max(ridge * 0.3, ridge0); break
        row['nev'] = nev; row['sec'] = time.time() - t_it; rows.append(row)
        if it % 10 == 0: log('armC', it, row)
        if not done: why = 'line search failed at ridge 1'; break
    np.save(os.path.join(RUN, 'th_armC.npy'), th)
    return dict(rows=rows, stop=why)

# ------------------------------------------------------------------ main
if MODE in ('size', 'known', 'part1', 'regime'):
    cands, cinfo = build_candidates(); log('candidates', cinfo['n_per_family'], 'dropped', len(cinfo['dropped_inside_sub4_span']))
    tang = [check_tangent(cands[k]) for k in (0, 61, 100)] if len(cands) > 100 else []; log('tangent check (rms of FD d ln psi/dt - f)', tang)

if MODE == 'size':
    rng = np.random.default_rng(3); pick = rng.choice(len(cands), 4, replace=False); out = []
    for k in pick:
        c = cands[k]; t1 = time.time(); sc = scores(c); t2 = time.time(); g = gains(c, sc); t3 = time.time()
        out.append(dict(label=c['label'], t_scores=t2 - t1, t_gains=t3 - t2, **g)); log('size', out[-1])
    t1 = time.time(); amp.solve(psi0, x0phi=phi0, tol=1e-13); t_solve = time.time() - t1
    ac = arm_C(maxit=2)
    tc = float(np.mean([r['sec'] for r in ac['rows'][:2]]))
    tcand = float(np.mean([o['t_scores'] + o['t_gains'] for o in out]))
    proj = dict(n_cand=len(cands), sec_per_candidate=tcand, part1_sec=tcand * len(cands) * 1.2, sec_per_armC_iter=tc, armC_sec=tc * 300, one_EFN_solve_sec=t_solve,
                threads=int(os.environ.get('NUMBA_NUM_THREADS', '0')))
    proj['total_core_h'] = (proj['part1_sec'] + proj['armC_sec']) * max(proj['threads'], 1) / 3600
    save('size.json', dict(samples=out, armC_first=ac['rows'], projection=proj)); log('SIZE', proj); sys.exit(0)

if MODE == 'known':
    rng = np.random.default_rng(5); pick = rng.choice(len(cands), 5, replace=False); out = []
    for k in pick:
        c = cands[k]; sc = scores(c); fd4 = fd_slope(c, 1e-4); fd3 = fd_slope(c, 1e-3); rich, rich_err = romberg_slope(c)
        out.append(dict(label=c['label'], S_F_HF=sc['S_F'], S_F_bond=sc['S_F_bond'], fd_1e3=fd3, fd_1e4=fd4, fd_richardson=rich,
                        fd_romberg_est_err_rel=rich_err / abs(rich), rel_err=abs(sc['S_F'] - rich) / abs(rich), rel_err_fd1e4=abs(sc['S_F'] - fd4) / abs(fd4)))
        log('known', out[-1])
    save('known.json', dict(identities=ident, candidates=out, pass_1e6=bool(all(o['rel_err'] < 1e-6 for o in out)))); log('KNOWN DONE'); sys.exit(0)

if MODE == 'part1':
    rows = []
    for k, c in enumerate(cands):
        sc = scores(c); g = gains(c, sc); rows.append(dict(label=c['label'], family=c['family'], var_perp_over_raw=c['var_perp_over_raw'], **sc, **g))
        if k % 10 == 0: log('part1', k, len(cands), rows[-1]); save('part1_rows.json', dict(cinfo=cinfo, rows=rows))
    save('part1_rows.json', dict(cinfo=cinfo, identities=ident, rows=rows, start=dict(E_var0=E_var0, EFN0=EFN0, err0=err0, E0=E0)))
    log('PART1 DONE'); sys.exit(0)

if MODE == 'armC':
    t = time.time(); ac = arm_C(); ac['time_s'] = time.time() - t; ac['threads'] = os.environ.get('NUMBA_NUM_THREADS'); ac['kick'] = KICK; ac['kseed'] = KSEED
    save(f'armC_kick{KICK:g}_s{KSEED}.json' if KICK else 'armC.json', ac); log('ARMC DONE', ac['stop'], ac['rows'][-1]); sys.exit(0)

if MODE == 'regime':
    """addendum (items 139g/140c): near or far regime of the trained sub4 state."""
    rb = float(np.sum(p0 * rho0)); q = p0 * rho0 / rb; delta = float(np.sqrt(np.sum(p0 * (rho0 - rb) ** 2)) / rb)
    a_ = dict(delta=delta, rho_hat_min=float(rho0.min() / rb), rho_min_raw=float(rho0.min()), share_p_rho_hat_below_half=float(np.sum(p0[rho0 / rb < 0.5])),
              share_p_rho_raw_below_half=float(np.sum(p0[rho0 < 0.5])), rho_mean_p=rb, note='rho = phi/|psi| with sum n phi^2 = sum n psi^2 = 1; rho_hat = rho/<rho>_p')
    LA = np.stack([Lop(psi0, np.eye(D)[:, k], False) for k in range(D)], 1)          # dense L_A (function space), column k = L_A e_k
    sp_ = np.sqrt(p0); Sa = (sp_[:, None] * LA) / sp_[None, :]; asym = float(np.abs(Sa - Sa.T).max() / np.abs(Sa).max()); Sa = 0.5 * (Sa + Sa.T)
    ev, V = np.linalg.eigh(Sa); null = int((ev < 1e-10 * ev.max()).sum()); keep = ev > 1e-10 * ev.max()
    rng = np.random.default_rng(17); pick = rng.choice(len(cands), 10, replace=False); rows = []
    for k in pick:
        c = cands[k]; f = c['f']; sc = scores(c); g = Lop(psi0, f, True)
        y = V[:, keep] @ ((V[:, keep].T @ (sp_ * g)) / ev[keep]); w = y / sp_; res = float(np.sqrt(np.sum(p0 * (LA @ w - g) ** 2) / np.sum(p0 * g ** 2)))
        mix = float(np.sum(q * g)); wq = w - np.sum(q * w); term = -(EL0 - EFN0) * wq; cvq = float(np.sum(q * term))
        sd_plain = float(np.sqrt(np.sum(q * (g - mix) ** 2))); sd_cv = float(np.sqrt(np.sum(q * (term - cvq) ** 2)))
        rows.append(dict(label=c['label'], S_F_HF=sc['S_F'], lead_order=-2 * mix, rel_err_lead=abs(-2 * mix - sc['S_F']) / abs(sc['S_F']),
                         identity_140a_relerr=abs(cvq - mix) / abs(mix), poisson_res=res, sd_plain=sd_plain, sd_cv=sd_cv, ratio=sd_cv / sd_plain))
        log('regime', rows[-1])
    r = np.array([x['ratio'] for x in rows]); e = np.array([x['rel_err_lead'] for x in rows])
    summ = dict(ratio_median=float(np.median(r)), ratio_min=float(r.min()), ratio_max=float(r.max()), ratio_q25=float(np.percentile(r, 25)), ratio_q75=float(np.percentile(r, 75)),
                relerr_lead_median=float(np.median(e)), relerr_lead_min=float(e.min()), relerr_lead_max=float(e.max()),
                relerr_lead_vector=float(np.linalg.norm([x['lead_order'] - x['S_F_HF'] for x in rows]) / np.linalg.norm([x['S_F_HF'] for x in rows])),
                LA_symmetrised_asym=asym, LA_null_dim=null, reading='near' if np.median(r) < 0.2 else ('far' if np.median(r) > 0.5 else 'between'))
    save('regime_4x4.json', dict(a=a_, rows=rows, summary=summ)); log('REGIME', a_, summ); sys.exit(0)

# ------------------------------------------------------------------ arm W' (kicked) and the W round-1 check: il_split's production rounds
def run_W(th, maxr, stop_frac=0.1):
    m8 = Model('sub8', 'sub8'); st_cur = st0; rows = [dict(round=0, odd_norm=odd_norm(th), E_var_over_err0=(st0['E_var'] - E0) / err0, E_FN_over_err0=1.0)]
    for k in range(1, maxr + 1):
        t1 = time.time(); s_c = np.where(st_cur['psi'] >= 0, 1, -1).astype(np.int8); b_c = st_cur['phi'] / np.sqrt(np.sum(n * st_cur['phi'] ** 2))
        th, r, st_new = P['candidate'](m8, th, b_c, s_c, f'round{k}', st_cur)
        rows.append(dict(round=k, odd_norm=odd_norm(th), E_var_over_err0=(st_new['E_var'] - E0) / err0, E_FN_over_err0=(st_new['E_FN'] - E0) / err0, guarantee_over_err0=r['guarantee_over_err'],
                         drop_actual_over_err0=r['drop_actual_over_err'], iters=r['iters'], sec=time.time() - t1))
        log('W', k, rows[-1]); st_cur = st_new
        if rows[-1]['E_FN_over_err0'] <= stop_frac: break
    return rows
if MODE == 'armW':
    m8 = Model('sub8', 'sub8'); th = m8.start(th4) + kick_vec(); t = time.time()
    rows = run_W(th, int(os.environ.get('WMAX', '30')), float(os.environ.get('WSTOP', '0.1')))
    save(f'armW_kick{KICK:g}_s{KSEED}.json', dict(rows=rows, kick=KICK, kseed=KSEED, time_s=time.time() - t, threads=os.environ.get('NUMBA_NUM_THREADS'))); log('ARMW DONE'); sys.exit(0)

# ------------------------------------------------------------------ second order on the odd subspace (sub8 candidates)
if MODE == 'secorder':
    """At the symmetric point every odd first derivative of psi vanishes, so for any functional F(psi) the odd-odd Hessian is EXACTLY
    H_ab = sum_u dF/dpsi_u * d2 psi_u / dtheta_a dtheta_b (no first-derivative term, no response of phi).  d2psi from a central difference of the
    production Jacobian (raw_jac) along each odd basis vector (h = 1e-4; check at h = 2e-4).  Functionals (all minimised):
      E_var: dF/dpsi = 2 n (H psi - E psi)/<psi,psi>;  E_FN: dF/dpsi_raw = n g_true / |psi_raw| (Hellmann-Feynman);  -ln overlap at frozen phi:
      F = -ln sum n s0 phi psi + 0.5 ln sum n psi^2."""
    m8 = Model('sub8', 'sub8'); th0 = m8.start(th4); raw0, J0 = m8.raw_jac(th0); nr = float(np.sqrt(np.sum(n * raw0 * raw0))); psi = raw0 / nr
    phis = np.where(raw0 >= 0, 1.0, -1.0) * phi0
    dE_var = 2 * n * (sec.Hv(raw0) - E_var0 * raw0) / nr ** 2
    dE_FN = n * gtrue0 / nr
    dOv = -(n * phis / float(np.sum(n * phis * raw0)) - n * raw0 / nr ** 2)
    def hessians(h):
        K = EODD.shape[1]; d2 = np.zeros((D, K, K))
        for b in range(K):
            _, Jp = m8.raw_jac(th0 + h * EODD[:, b]); _, Jm = m8.raw_jac(th0 - h * EODD[:, b]); d2[:, :, b] = ((Jp - Jm) / (2 * h)) @ EODD
        Hs = {}
        for name, gF in (('E_FN', dE_FN), ('E_var', dE_var), ('ovl', dOv)):
            Hm = np.einsum('u,uab->ab', gF, d2); Hs[name] = Hm if False else 0.5 * (Hm + Hm.T); Hs[name + '_asym'] = float(np.abs(Hm - Hm.T).max() / np.abs(Hm).max())
        return Hs
    Ha = hessians(2.5e-5); Hb = hessians(5e-5); Hc = hessians(1e-4)
    H1 = {k: (4 * Ha[k] - Hb[k]) / 3 for k in ('E_FN', 'E_var', 'ovl')}; H2 = {k: (4 * Hb[k] - Hc[k]) / 3 for k in ('E_FN', 'E_var', 'ovl')}      # Richardson in h
    for k in ('E_FN', 'E_var', 'ovl'): H1[k + '_asym'] = Ha[k + '_asym']
    out = dict(hessian_rel_change_richardson=dict((k, float(np.abs(H1[k] - H2[k]).max() / np.abs(H1[k]).max())) for k in ('E_FN', 'E_var', 'ovl')),
               hessian_rel_change_h_plain=dict((k, float(np.abs(Ha[k] - Hb[k]).max() / np.abs(Ha[k]).max())) for k in ('E_FN', 'E_var', 'ovl')),
               asym=dict((k, H1[k + '_asym']) for k in ('E_FN', 'E_var', 'ovl')), lowest={}, sign_check_firstorder={})
    def EFN_t(v, t):
        r = m8.raw(th0 + t * v); ps = r / np.sqrt(np.sum(n * r * r)); return amp.solve(ps, x0phi=phi0, tol=1e-13)[0]
    def Evar_t(v, t):
        r = m8.raw(th0 + t * v); ps = r / np.sqrt(np.sum(n * r * r)); return float(np.sum(n * ps * sec.Hv(ps)))
    def Fov_t(v, t):
        r = m8.raw(th0 + t * v); return float(-np.log(np.sum(n * phis * r)) + 0.5 * np.log(np.sum(n * r * r)))
    # check the analytic Hessian against a direct second difference of each functional along the lowest E_FN vector
    ev = {}; vecs = {}
    for name in ('E_FN', 'E_var', 'ovl'):
        w, U = np.linalg.eigh(H1[name]); ev[name] = w; vecs[name] = U
    v = EODD @ vecs['E_FN'][:, 0]; hh = 1e-6
    out['direct_second_difference_check'] = dict(
        E_FN=((EFN_t(v, hh) + EFN_t(v, -hh) - 2 * EFN0) / hh ** 2) / ev['E_FN'][0],
        E_var=((Evar_t(v, hh) + Evar_t(v, -hh) - 2 * E_var0) / hh ** 2) / float(vecs['E_FN'][:, 0] @ H1['E_var'] @ vecs['E_FN'][:, 0]),
        ovl=((Fov_t(v, hh) + Fov_t(v, -hh) - 2 * Fov_t(v, 0.0)) / hh ** 2) / float(vecs['E_FN'][:, 0] @ H1['ovl'] @ vecs['E_FN'][:, 0]))
    log('hessian checks', out['hessian_rel_change_richardson'], out['direct_second_difference_check'])
    out['eigenvalues_lowest10'] = {k: ev[k][:10].tolist() for k in ev}; out['n_negative'] = {k: int((ev[k] < 0).sum()) for k in ev}
    NV = 5
    for name in ('E_FN', 'E_var', 'ovl'):
        rows = []
        for i in range(NV):
            u = vecs[name][:, i]; v = EODD @ u; lam = ev[name][i]
            tF, EF_, _ = line_min(lambda t: EFN_t(v, t), EFN0, 0.0, t0=1e-4); tV, EV_, _ = line_min(lambda t: Evar_t(v, t), E_var0, 0.0, t0=1e-4)
            row = dict(eig=float(lam), G_FN=(EFN0 - EF_) / err0, t_FN=tF, G_var=(E_var0 - EV_) / err0, t_var=tV,
                       E_FN_curv_along=float(u @ H1['E_FN'] @ u), E_var_curv_along=float(u @ H1['E_var'] @ u), ovl_curv_along=float(u @ H1['ovl'] @ u))
            # quadratic + quartic model F(t) - F0 = lam/2 t^2 + b t^4 (exactly even in t: t -> -t is the symmetry), b fitted at t_f; gain = lam^2/(16 b)
            for fn, fname, F0, curv in ((EFN_t, 'FN', EFN0, row['E_FN_curv_along']), (Evar_t, 'var', E_var0, row['E_var_curv_along'])):
                if curv >= 0: row[f'quartic_{fname}'] = 'curvature >= 0: model gain 0'; continue
                tref = np.sqrt(2 * err0 / abs(curv)); preds = {}
                for mult in (0.5, 1.0, 2.0):
                    tf = mult * tref; b = (fn(v, tf) - F0 - 0.5 * curv * tf ** 2) / tf ** 4
                    preds[f't_fit={mult:g}*t_ref'] = (curv ** 2 / (16 * b)) / err0 if b > 0 else None
                row[f'quartic_{fname}'] = dict(t_ref=float(tref), pred_gain_over_err0=preds)
            rows.append(row); log('secorder', name, i, row)
        out['lowest'][name] = rows
    # overlaps |cos| between the lowest-5 eigenvectors of the three functionals (Euclidean in the orthonormal odd basis of theta8)
    out['abs_cos'] = {}
    for a_, b_ in (('E_FN', 'E_var'), ('E_FN', 'ovl'), ('E_var', 'ovl')):
        C = np.abs(vecs[a_][:, :NV].T @ vecs[b_][:, :NV]); out['abs_cos'][f'{a_}~{b_}'] = C.tolist()
        # subspace overlap: singular values of the 5x5 block (principal cosines)
        out['abs_cos'][f'{a_}~{b_}_principal'] = np.linalg.svd(vecs[a_][:, :NV].T @ vecs[b_][:, :NV], compute_uv=False).tolist()
    np.savez(os.path.join(RUN, 'secorder_hessians.npz'), **{k: H1[k] for k in ('E_FN', 'E_var', 'ovl')}, EODD=EODD)
    save('secorder.json', out); log('SECORDER DONE'); sys.exit(0)

# ------------------------------------------------------------------ summary of Part 1 (reads part1_rows.json; no new physics)
def part1_summary(rows):
    from itertools import combinations
    G_FN = np.array([r['G_FN'] for r in rows]); G_var = np.array([r['G_var'] for r in rows]); out = dict(n=len(rows))
    keys = ('S_E', 'S_O', 'S_F', 'S_J', 'S_F_broken'); S = {k: np.array([r[k] for r in rows]) for k in keys}
    out['spearman'] = {k: dict(G_FN=float(spearmanr(np.abs(S[k]), G_FN)[0]), G_var=float(spearmanr(np.abs(S[k]), G_var)[0])) for k in keys}
    out['cosine'] = {f'{a}~{b}': float(S[a] @ S[b] / np.linalg.norm(S[a]) / np.linalg.norm(S[b])) for a, b in combinations(('S_E', 'S_O', 'S_F', 'S_J'), 2)}
    out['cosine_abs_vectors'] = {f'{a}~{b}': float(np.abs(S[a]) @ np.abs(S[b]) / np.linalg.norm(S[a]) / np.linalg.norm(S[b])) for a, b in combinations(('S_E', 'S_O', 'S_F', 'S_J'), 2)}
    out['top10_sum_G_FN'] = {k: float(G_FN[np.argsort(-np.abs(S[k]))[:10]].sum()) for k in keys}
    out['top10_sum_G_FN']['oracle_G_FN'] = float(np.sort(G_FN)[::-1][:10].sum())
    out['top10_overlap_SF_SE'] = int(len(set(np.argsort(-np.abs(S['S_F']))[:10]) & set(np.argsort(-np.abs(S['S_E']))[:10])))
    out['top10_ratio_SF_over_SE'] = out['top10_sum_G_FN']['S_F'] / out['top10_sum_G_FN']['S_E']
    c = out['cosine']['S_E~S_F']; out['share_SF_not_in_SE_1mcos2'] = 1 - c ** 2
    out['spearman_G_FN_G_var'] = float(spearmanr(G_FN, G_var)[0])
    out['G_FN_stats'] = dict(max=float(G_FN.max()), median=float(np.median(G_FN)), sum=float(G_FN.sum()))
    out['G_var_stats'] = dict(max=float(G_var.max()), median=float(np.median(G_var)), sum=float(G_var.sum()))
    for fam in ('J5', 'Jall'):
        idx = [i for i, r in enumerate(rows) if r['family'] == fam]
        if len(idx) > 3: out[f'spearman_{fam}'] = {k: float(spearmanr(np.abs(S[k][idx]), G_FN[idx])[0]) for k in ('S_E', 'S_O', 'S_F', 'S_J')}
    dS = out['spearman']['S_F']['G_FN'] - out['spearman']['S_E']['G_FN']; r_ = out['top10_ratio_SF_over_SE']
    out['reading'] = 'WALKERS ADD TO THE CHOICE' if r_ >= 1.3 else ('NO ADDITION' if (r_ < 1.1 and abs(dS) < 0.05) else 'between: reported as measured')
    out['broken_passes'] = bool(out['spearman']['S_F_broken']['G_FN'] < 0.5)
    return out
if MODE == 'summary1':
    z = json.load(open(os.path.join(RUN, 'part1_rows.json'))); out = part1_summary(z['rows']); out['cinfo'] = {k: v for k, v in z['cinfo'].items()}
    save('part1_summary.json', out); print(json.dumps(out, indent=1, default=float)); sys.exit(0)

# ------------------------------------------------------------------ theory item 145: second derivative of E_FN along an odd sub8 direction
if MODE == 'item145':
    """E_FN'' = <2 Gamma_B(f) - L_B h>_phi^2  -  2 sum_n |<phi_n|L_B f|phi>|^2/(E_n - E_FN)   (item 145b), f = d ln|psi|/dt, h = d^2 ln|psi|/dt^2,
    along theta8(t) = theta8_0 + t v, v unit in the orthonormal odd basis. Exact side: v^T H v (Richardson Hessian of MODE secorder) and a Romberg
    second difference of E_FN(t). Excited states: FULL eigendecomposition of the 441 x 441 symmetric (gauge-transformed) H_FN built with the production
    kernels S._diag_fn / S._offdiag_fn. Broken version: allowed pairs (L_A, Gamma_A) in place of blocked pairs."""
    S_ = P['S']; m8 = Model('sub8', 'sub8'); th0 = m8.start(th4); raw0 = m8.raw(th0)
    s = np.where(psi0 >= 0, 1, -1).astype(np.int8); a = np.maximum(a0 / np.sqrt(np.sum(n * a0 * a0)), 1e-15)
    Dg = np.empty(D); S_._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, sec.d0, Dg); sq = sec.sq
    A = np.zeros((D, D))
    for k in range(D):
        y = np.zeros(D); y[k] = 1.0; x = y / sq; o = np.empty(D); S_._offdiag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, x, o); A[:, k] = Dg * y - sq * o
    asym = float(np.abs(A - A.T).max()); A = 0.5 * (A + A.T); En, Y = np.linalg.eigh(A); y0 = Y[:, 0] * np.sign(Y[:, 0].sum())
    yphi = sq * phi0 / np.linalg.norm(sq * phi0); chk = dict(H_FN_asym=asym, E0_eigh_minus_EFN0=float(En[0] - EFN0), overlap_ground=float(abs(y0 @ yphi)), gap=float(En[1] - En[0]))
    log('H_FN full', chk)
    def Gam(f, blocked):
        """Gamma_S(f)(x) = 1/2 sum_{y in S(x)} k (a_y/a_x)(f_x - f_y)^2 = 1/2 [L_S(f^2) - 2 f L_S f]  (identity of Dirichlet forms)"""
        return 0.5 * (Lop(psi0, f * f, blocked) - 2 * f * Lop(psi0, f, blocked))
    Hz = np.load(os.path.join(RUN, 'secorder_hessians.npz')); HF = Hz['E_FN']; w, U = np.linalg.eigh(HF)
    rng = np.random.default_rng(23); dirs = [('lowest_E_FN_eigvec', U[:, 0])] + [(f'random_{i}', (lambda r: r / np.linalg.norm(r))(rng.standard_normal(EODD.shape[1]))) for i in range(2)]
    def EFN_t(v, t):
        r = m8.raw(th0 + t * v); ps = r / np.sqrt(np.sum(n * r * r)); return amp.solve(ps, x0phi=phi0, tol=1e-14)[0]
    def romberg2(v, h0=4e-5, K=6):
        T = [[(EFN_t(v, h0 / 2 ** k) + EFN_t(v, -h0 / 2 ** k) - 2 * EFN0) / (h0 / 2 ** k) ** 2] for k in range(K)]
        for k in range(1, K):
            for j in range(1, k + 1): T[k].append(T[k][j - 1] + (T[k][j - 1] - T[k - 1][j - 1]) / (4 ** j - 1))
        return min(((abs(T[k][j] - T[k][j - 1]), T[k][j]) for k in range(1, K) for j in range(1, k + 1)), key=lambda x: x[0])
    def derivs(v):
        """f = (J v)/raw;  psi'' = d/dt (J(theta0 + t v) v) by central differences at 2.5e-5 and 5e-5, Richardson;  h = psi''/psi - f^2."""
        _, J0 = m8.raw_jac(th0); f = (J0 @ v) / raw0
        def d2(hh):
            _, Jp = m8.raw_jac(th0 + hh * v); _, Jm = m8.raw_jac(th0 - hh * v); return (Jp @ v - Jm @ v) / (2 * hh)
        pp = (4 * d2(2.5e-5) - d2(5e-5)) / 3; return f, pp / raw0 - f * f
    phi2 = n * phi0 ** 2; phi2 = phi2 / phi2.sum(); rows = []
    for lab, u in dirs:
        v = EODD @ u; f, h = derivs(v); exactH = float(u @ HF @ u); fde, fdv = romberg2(v)      # romberg2 returns (error estimate, value)
        out_ = dict(label=lab, f_rms_p=float(np.sqrt(np.sum(p0 * (f - np.sum(p0 * f)) ** 2))), h_rms_p=float(np.sqrt(np.sum(p0 * (h - np.sum(p0 * h)) ** 2))),
                    exact_hessian_vHv=exactH, exact_fd_romberg=fdv, fd_err_est=fde)
        for tag, bl in (('blocked', True), ('broken_allowed', False)):
            stat = float(np.sum(phi2 * (2 * Gam(f, bl) - Lop(psi0, h, bl))))
            X = -Lop(psi0, f, bl); mel = Y[:, 1:].T @ (X * y0); terms = mel ** 2 / (En[1:] - En[0]); relax = float(-2 * terms.sum())
            out_[tag] = dict(static_i=stat, relax_ii=relax, sum=stat + relax, rel_err_vs_fd=abs(stat + relax - fdv) / abs(fdv), rel_err_vs_vHv=abs(stat + relax - exactH) / abs(exactH),
                             ratio_abs_ii_over_i=abs(relax) / abs(stat) if stat != 0 else None,
                             share_ii_lowest5=float(terms[:5].sum() / terms.sum()) if terms.sum() > 0 else None)
        # item 145g: F = psi''/psi = h + f^2; E_FN'' = (a) -<L_B F>_phi2 + (b) 2<f L_B f>_phi2 + (c) relaxation;  E_var'' = (a') 2 Cov_p(F, E_L) + (b') 2<f,(E_L - E + L_A - L_B) f>_p
        F_ = h + f * f; a_ = float(-np.sum(phi2 * Lop(psi0, F_, True))); b_ = float(2 * np.sum(phi2 * f * Lop(psi0, f, True))); c_ = out_['blocked']['relax_ii']
        ap = 2 * cov(F_, EL0); bp = float(2 * np.sum(p0 * f * ((EL0 - E_var0) * f + Lop(psi0, f, False) - Lop(psi0, f, True))))
        HV = Hz['E_var']; exV = float(u @ HV @ u)
        def EV_t(t):
            r = m8.raw(th0 + t * v); ps = r / np.sqrt(np.sum(n * r * r)); return float(np.sum(n * ps * sec.Hv(ps)))
        T = [[(EV_t(4e-5 / 2 ** k) + EV_t(-4e-5 / 2 ** k) - 2 * E_var0) / (4e-5 / 2 ** k) ** 2] for k in range(6)]
        for k in range(1, 6):
            for j in range(1, k + 1): T[k].append(T[k][j - 1] + (T[k][j - 1] - T[k - 1][j - 1]) / (4 ** j - 1))
        feV, fdV = min(((abs(T[k][j] - T[k][j - 1]), T[k][j]) for k in range(1, 6) for j in range(1, k + 1)), key=lambda x: x[0])
        out_['item145g'] = dict(EFN_a=a_, EFN_b=b_, EFN_c=c_, EFN_sum=a_ + b_ + c_, EFN_exact_fd=fdv, EFN_rel_err=abs(a_ + b_ + c_ - fdv) / abs(fdv),
                               Evar_a=ap, Evar_b=bp, Evar_sum=ap + bp, Evar_exact_vHv=exV, Evar_exact_fd=fdV, Evar_fd_err_est=feV, Evar_rel_err=abs(ap + bp - fdV) / abs(fdV))
        rows.append(out_); log('145', out_)
    res145 = dict(check=chk, rows=rows, method='full eigendecomposition of H_FN (441 x 441, numpy eigh) for the relaxation sum; exact side: Hessian v^T H v (secorder, Richardson) and Romberg 2nd difference of E_FN(t)',
                  normalisation='t = Euclidean step in theta8 along a unit vector of the orthonormal odd basis (e_a - e_b)/sqrt2; energies are total sector energies (not per site)',
                  passes=bool(all(r['blocked']['rel_err_vs_fd'] < 1e-6 for r in rows)), broken_fails=bool(all(r['broken_allowed']['rel_err_vs_fd'] > 1e-3 for r in rows)))
    save('item145.json', res145); log('ITEM145 DONE', res145['passes'], res145['broken_fails']); sys.exit(0)
