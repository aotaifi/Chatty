"""il_six.py DAT BASE_OUT OUT RUN (env NV=2 NG_INNER=2 NROUND=1 STOP=pilot|full): S6 right criterion at 6x6, exact sums, signs from the form.
Start = stored pair product (S180 base, 1296 f params, projected A1).  Arms (design 2026-12-22_imitation_loop_6x6.md, S6):
 V: natural-gradient (SR) energy minimisation with exact line search.  dE/df = 2c with c = sum W t Dh, t = (H - E) psi_hat (exact pass, target column);
    step d = -(S + eps mu)^-1 c, S = Cov(O,O) of the pass; parabolic line search on E_var (exact tables).  Stop: |grad| < 1e-6 of start, or |dE_var| < 1e-3 of the current FN error per step over 5 steps.
 G: from V's end, frozen-state rounds: b = exact FN state (phi, normalised), s0 = sign(psi), M_b(a) = sum_blocked k (b_x^2 a_y/a_x + b_y^2 a_x/a_y) (= <b|H_FN[a] - d0|b>); minimise over f with NG steps
    (g_M = sum W (g_true(s0 a, b) s0 sign(raw) / sqrt_nrm) Dh from the pass), exact line search on M.  Known case per round: E_FN(s0 a_new) <= E_FN(old) - [M_old - M_new]/<b|b>.
 Pilot (STOP=pilot): NV V iterations, then one G round capped at NG_INNER inner iterations; the cost of every operation is recorded (core-h = wall x 64 allocated cores).
Results RUN/results.json (resumable: f is saved after every accepted step in OUT/six_f_*.npy)."""
import os, sys, json, time, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, fs_lib as F, symk6lib as S
DAT, BOUT, OUT, RUN = sys.argv[1:5]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '64')); T0 = time.time(); RIDGE = float(os.environ.get('RIDGE', '1e-5'))
NV = int(os.environ.get('NV', '2')); NG_INNER = int(os.environ.get('NG_INNER', '2')); NROUND = int(os.environ.get('NROUND', '1')); STOP = os.environ.get('STOP', 'pilot')
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS six', *a, flush=True)
def core_h(): return (time.time() - T0) / 3600 * NT
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0']); n = sec.n; D = sec.D; E0 = sec.E0
b0 = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/base.json')); z0 = np.load(f'{BOUT}/base.npz'); f0 = np.load(f'{BOUT}/f_base.npy')
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=lambda *a: None, scale=b0['scale']); site = ctx.site; amp = ctx.amp
zo = np.load(f'{OUT}/orb.npz'); ids, osz = zo['ids'], zo['osz']
rp = f'{RUN}/results.json'; res = json.load(open(rp)) if os.path.exists(rp) else {}
def save(): json.dump(res, open(rp, 'w'), indent=1, default=float)
def nrm2(v): return float(np.sum(n * v * v))
def Evar(psi): return float(np.sum(n * psi * sec.Hv(psi)))
def fpath(tag): return f'{OUT}/six_f_{tag}.npy'
def cost(row, t0): row['sec'] = time.time() - t0; row['core_h'] = row['sec'] / 3600 * NT; return row

def run_pass(tag, f, psi, sqrt_nrm, tcols):
    mp = f'{OUT}/pass_{tag}_merged.npz'
    if os.path.exists(mp): z_ = np.load(mp); return {k: z_[k] for k in z_.files}
    inp = f'{OUT}/pass_{tag}_in.npz'
    np.savez(inp, f=f, scale=ctx.scale, sqrt_nrm=sqrt_nrm, psi_ids=psi[ids], T_ids=np.stack([t[ids] for t in tcols], 1))
    env = dict(os.environ, NUMBA_NUM_THREADS=os.environ.get('PASS_NT', '16'), OPENBLAS_NUM_THREADS=os.environ.get('PASS_NT', '16'), OMP_NUM_THREADS=os.environ.get('PASS_NT', '16')); procs = []
    for i in range(4):
        if not os.path.exists(f'{OUT}/pass_{tag}_part{i}.npz'):
            procs.append(subprocess.Popen([sys.executable, f'{HERE}/il_pass.py', DAT, OUT, tag, f'{i}/4'], env=env, stdout=open(f'{RUN}/il_pass_{tag}_{i}.stdout', 'a'), stderr=subprocess.STDOUT))
    for p in procs: assert p.wait() == 0, f'pass {tag} failed'
    P = None
    for i in range(4):
        zz = np.load(f'{OUT}/pass_{tag}_part{i}.npz'); d = {k: zz[k] for k in zz.files}; P = d if P is None else {k: P[k] + d[k] for k in P}
    np.savez(mp, **P)
    for i in range(4): os.remove(f'{OUT}/pass_{tag}_part{i}.npz')
    os.remove(inp); return P

def pline(fun, f0v, slope, t0, maxev=5, tag=''):
    """parabolic line search: returns (t, value, evals) with the lowest value found; slope = derivative at 0 (negative for a descent direction)."""
    pts = {0.0: f0v}; t = t0; ev = 0
    for k in range(maxev):
        v = fun(t); pts[t] = v; ev += 1; q = (v - f0v - slope * t) / t ** 2
        tn = -slope / (2 * q) if q > 0 else 2 * t
        log(tag, 'line eval', k, 't', t, 'value-f0', v - f0v, 'next', tn)
        if v < f0v and abs(tn - t) < 0.15 * t: break
        t = min(max(tn, t / 10), 10 * t) if v >= f0v else min(max(tn, t / 4), 4 * t)
        if t in pts: break
    tb = min(pts, key=pts.get); return tb, pts[tb], ev

def state_full(f, x0=None, raw=None):
    raw = ctx.psi_raw(f) if raw is None else raw; sq = float(np.sqrt(nrm2(raw))); psi = raw / sq
    E, phi, info = amp.solve(psi, x0phi=x0, tol=1e-8); return dict(raw=raw, psi=psi, sqrt_nrm=sq, E_FN=E, phi=phi, info=info)

# ---------------------------------------------------------------- start
t0 = time.time(); st = dict(psi=z0['psi'], phi=z0['phi'], sqrt_nrm=b0['sqrt_nrm']); Ev0 = Evar(st['psi'])
res.setdefault('start', dict(E_var_site=site(Ev0), E_FN_site=b0['E_FN_site'], E_var_site_base_json=b0['E_var_site'], ridge=RIDGE, n_orbit_reps=len(ids), t_Evar=time.time() - t0)); save(); log('start', res['start'])
err_start_total = b0['E_FN_site'] * N

# ---------------------------------------------------------------- V arm
f = f0.copy(); stc = st; Ev = Ev0; Vrows = res.setdefault('V', []); grad0 = res.get('grad0')
for k in range(1, NV + 1):
    if k <= len(Vrows):
        f = np.load(fpath(f'v{k}')); stc = None; continue
    if stc is None: stc = state_full(f); Ev = Evar(stc['psi'])
    tk = time.time(); psi = stc['psi']; Hp = sec.Hv(psi); E = float(np.sum(n * psi * Hp)); t = Hp - E * psi
    P = run_pass(f'v{k}', f, psi, stc['sqrt_nrm'], [t]); S_, c, Ov, nr = I.analyse(P); c = c[0]; gnorm = 2 * float(np.linalg.norm(c)); t_pass = time.time() - tk
    if grad0 is None: grad0 = gnorm; res['grad0'] = grad0
    x, mu, ev = F.ridge_solve(S_, c, RIDGE); d = -x; slope = 2 * float(c @ d); log('V', k, 'E_var_site', site(E), '|grad|', gnorm, 'slope', slope, 'pass s', t_pass)
    cache = {}
    def fun(tau):
        raw = ctx.psi_raw(f + tau * d.reshape(N, N)); psi_ = raw / np.sqrt(nrm2(raw)); v = Evar(psi_); cache[tau] = raw; return v
    tau, Enew, nev = pline(fun, E, slope, 1.0, tag=f'V{k}')
    if Enew >= E: res.setdefault('V_failed', []).append(k); save(); log('V line search failed'); break
    f = f + tau * d.reshape(N, N); np.save(fpath(f'v{k}'), f); raw = cache[tau]; cache.clear(); t_line = time.time() - tk - t_pass
    tf = time.time(); stc = state_full(f, x0=stc.get('phi'), raw=raw)
    row = dict(k=k, E_var_site=site(Enew), E_FN_site=site(stc['E_FN']), E_var_before_site=site(E), dE_var_over_err_FN=(E - Enew) / (stc['E_FN'] - E0), grad_norm=gnorm, grad_over_start=gnorm / grad0, tau=tau, line_evals=nev,
               t_pass_s=t_pass, t_line_s=t_line, t_state_s=time.time() - tf, core_h_step=(time.time() - tk) / 3600 * NT, core_h_total=core_h(), c_Sinv_norm=float(np.sqrt(c @ F.ridge_solve(S_, c, RIDGE)[0])))
    Vrows.append(row); save(); log('V row', row)
res['V_summary'] = dict(n_iter=len(Vrows)); save()
if STOP == 'pilot' and len(Vrows) >= NV:
    pass

# ---------------------------------------------------------------- G arm (pilot: one round, NG_INNER inner iterations)
def amp_of(raw): a = np.abs(raw); a = a / np.sqrt(nrm2(a)); return np.maximum(a, 1e-15)
def Mval(raw, b, s0):
    a = amp_of(raw); Dg = np.empty(D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s0, a, sec.d0, Dg); return float(np.sum(n * b * b * (Dg - sec.d0)))
def Etrial(raw, b, s0):
    a = amp_of(raw); Dg = np.empty(D); S._diag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s0, a, sec.d0, Dg); y = sec.sq * b; o = np.empty(D); S._offdiag_fn(amp.indptr, amp.idx, sec.J1h, sec.J2h, s0, b, o)
    Ay = Dg * y - sec.sq * o; return float(y @ Ay) / float(y @ y)
G = res.setdefault('G', [])
if len(Vrows) >= NV and not res.get('G_done'):
    fV = np.load(fpath(f'v{len(Vrows)}')) if Vrows else f0; tg = time.time()
    if stc is None or stc is st or 'raw' not in stc: stc = state_full(fV)
    Vend = dict(E_var_site=site(Evar(stc['psi'])), E_FN_site=site(stc['E_FN'])); res['V_end'] = Vend; save()
    for r in range(1, NROUND + 1):
        fc = fV.copy(); s0 = np.where(stc['psi'] >= 0, 1, -1).astype(np.int8); b = stc['phi'] / np.sqrt(nrm2(stc['phi'])); err_old = stc['E_FN'] - E0
        raw_c = stc['raw']; M_old = Mval(raw_c, b, s0); Mc = M_old; Etr_old = Etrial(raw_c, b, s0); log('G round', r, 'M_old', M_old, 'Etrial_old - E_FN', Etr_old - stc['E_FN'])
        hist = []
        for it in range(1, NG_INNER + 1):
            tk = time.time(); a = amp_of(raw_c); gt = amp.g_true(s0 * a, b); sth = np.where(raw_c >= 0, 1.0, -1.0)
            tcol = gt * s0 * sth                      # dM/df = sum n (g s0) sth Dp / nrm = sum W tcol Dh (Dh = Dp / sqrt_nrm)
            P = run_pass(f'g{r}_{it}', fc, stc['psi'], stc['sqrt_nrm'], [tcol]); S_, _, Ov, nr = I.analyse(P); gM = P['G'][0] / float(P['nr'])
            t_pass = time.time() - tk
            x, mu, ev = F.ridge_solve(S_, gM, RIDGE); dd = -x; slope = float(gM @ dd); cache = {}
            def fun(tau):
                raw = ctx.psi_raw(fc + tau * dd.reshape(N, N)); v = Mval(raw, b, s0); cache[tau] = raw; return v
            t1 = float(os.environ.get('G_TAU0', '1.0')); tau, Mn, nev = pline(fun, Mc, slope, t1, tag=f'G{r}.{it}')
            if Mn >= Mc: log('G line search failed'); break
            fc = fc + tau * dd.reshape(N, N); raw_c = cache[tau]; cache.clear(); Mc = Mn; np.save(fpath(f'g{r}_{it}'), fc)
            hist.append(dict(it=it, M=Mn, M_decrease=(M_old - Mn), gM_norm=float(np.linalg.norm(gM)), tau=tau, line_evals=nev, t_pass_s=t_pass, core_h_step=(time.time() - tk) / 3600 * NT)); log('G inner', hist[-1])
        tn = time.time(); G_ = M_old - Mc; a_n = amp_of(raw_c); fixed = state_full(None, x0=stc['phi'], raw=s0 * a_n); actual = state_full(None, x0=stc['phi'], raw=raw_c)
        row = dict(round=r, M_old=M_old, M_new=Mc, guarantee_site=G_ / N, guarantee_over_VFNerror=G_ / err_old, drop_fixed_signs_over_VFNerror=(stc['E_FN'] - fixed['E_FN']) / err_old, drop_actual_over_VFNerror=(stc['E_FN'] - actual['E_FN']) / err_old,
                   known_case_holds_fixed=bool(fixed['E_FN'] <= stc['E_FN'] - G_ + 1e-9 * abs(stc['E_FN'])), known_case_slack_site=(stc['E_FN'] - G_ - fixed['E_FN']) / N, Etrial_old_minus_EFN=Etr_old - stc['E_FN'],
                   E_FN_site_fixed=site(fixed['E_FN']), E_FN_site_actual=site(actual['E_FN']), inner=hist, t_solves_s=time.time() - tn, core_h_round=(time.time() - tg) / 3600 * NT, core_h_total=core_h())
        G.append(row); save(); log('G row', {k: v for k, v in row.items() if k != 'inner'})
        if STOP == 'pilot': break
        if row['drop_actual_over_VFNerror'] < 0.002: break
        fV = fc; stc = actual
    res['G_done'] = True
res['core_h_total'] = core_h(); save(); log('SIX DONE', res.get('V_end'), 'core_h', core_h())
