"""il_drive6.py DAT BASE_OUT OUT RUNDIR: 6x6 parts (i) and (ii) of the imitation loop (amp lead's authorisation 2026-12-22; FN-lead hold on arms F/H/T/broken: nothing else runs).
Start s2 = stored state rpT1_pp_17163493 (fully projected pair product, 1296 f params), psi/phi/f from the S180 base (BASE_OUT/base.npz, f_base.npy).
 (i) KNOWN 1: perfect storing psi_(k+1) = s0 phi_k (signs fixed), 5 rounds: E_var(k+1) <= E_FN(k) <= E_var(k).
     KNOWN 2: refit gradient: central finite difference of Ov(f) along two directions vs c.u (c = Cov(O, phi/psi) from the exact pass); the gradient of |t - psi_hat|^2 is -2c.
 (ii) ARM F round 1 from s2, target t = s phi_0 fixed, two Gauss-Newton iterations (ridge 1e-5 of mu, S180 main line), step 1 with halving if the overlap does not rise.
Resumable by stage.  Results RUNDIR/results.json."""
import os, sys, json, time, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, fs_lib as F, symk6lib as S
DAT, BOUT, OUT, RUN = sys.argv[1:5]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '64')); T0 = time.time(); RIDGE = 1e-5; EPS_FD = float(os.environ.get('EPS_FD', '2e-4'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS imit6', *a, flush=True)
def core_h(): return (time.time() - T0) / 3600 * NT
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0'])
b = json.load(open(f'/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/base.json')); z = np.load(f'{BOUT}/base.npz'); f0 = np.load(f'{BOUT}/f_base.npy')
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=log, scale=b['scale']); site = ctx.site; amp = ctx.amp
ids, osz = (lambda r: (r['ids'], r['osz']))(np.load(f'{OUT}/orb.npz')) if os.path.exists(f'{OUT}/orb.npz') else (None, None)
if ids is None:
    ids, osz = F.orbit_info(pidx); np.savez(f'{OUT}/orb.npz', ids=ids, osz=osz)
rp = f'{RUN}/results.json'; res = json.load(open(rp)) if os.path.exists(rp) else {}
def save(): json.dump(res, open(rp, 'w'), indent=1, default=float)
st0 = dict(psi=z['psi'], phi=z['phi'], sqrt_nrm=b['sqrt_nrm']); E0fn = b['E_FN_site']; E0var = b['E_var_site']
res['start'] = dict(E_var_site=E0var, E_FN_site=E0fn, scale=ctx.scale, ridge=RIDGE, eps_fd=EPS_FD, n_orbit_reps=len(ids)); save()
log('start', res['start'])

# ---------------------------------------------------------------- KNOWN 1: perfect storing
if 'known1' not in res:
    s0 = np.where(st0['psi'] >= 0, 1.0, -1.0); rows = [dict(k=0, E_var_site=E0var, E_FN_site=E0fn)]; phi = st0['phi']
    for k in range(1, 6):
        psi = s0 * phi; psi = psi / np.sqrt(np.sum(sec.n * psi * psi)); Ev = amp.evar_EL(psi)[0]
        E, phi, info = amp.solve(psi, x0phi=phi, tol=1e-8)
        rows.append(dict(k=k, E_var_site=site(Ev), E_FN_site=site(E), res=info['res'], matvecs=info['matvecs'])); log('known1', rows[-1])
    viol = []; slack = []
    for k in range(5):
        a1 = rows[k + 1]['E_var_site'] - rows[k]['E_FN_site']; a2 = rows[k]['E_FN_site'] - rows[k]['E_var_site']      # both must be <= 0
        slack.append(dict(k=k, Evar_next_minus_EFN=a1, EFN_minus_Evar=a2))
        if a1 > 1e-12 or a2 > 1e-12: viol.append(k)
    res['known1'] = dict(rows=rows, slack=slack, violations=viol, passed=not viol, core_h=core_h()); save(); log('KNOWN1', 'PASS' if not viol else f'VIOLATION {viol}')
st = None

# ---------------------------------------------------------------- exact pass runner (4 parts x 16 threads)
def run_pass(tag, f, stt, tcols):
    mp = f'{OUT}/pass_{tag}_merged.npz'
    if os.path.exists(mp): z_ = np.load(mp); return {k: z_[k] for k in z_.files}
    inp = f'{OUT}/pass_{tag}_in.npz'
    if not os.path.exists(inp):
        np.savez(inp, f=f, scale=ctx.scale, sqrt_nrm=stt['sqrt_nrm'], psi_ids=stt['psi'][ids], T_ids=np.stack([t[ids] for t in tcols], 1))
    env = dict(os.environ, NUMBA_NUM_THREADS='16', OPENBLAS_NUM_THREADS='16', OMP_NUM_THREADS='16'); procs = []
    for i in range(4):
        if not os.path.exists(f'{OUT}/pass_{tag}_part{i}.npz'):
            procs.append(subprocess.Popen([sys.executable, f'{HERE}/il_pass.py', DAT, OUT, tag, f'{i}/4'], env=env, stdout=open(f'{RUN}/il_pass_{tag}_{i}.stdout', 'a'), stderr=subprocess.STDOUT))
    for p in procs: assert p.wait() == 0, f'pass {tag} failed'
    P = None
    for i in range(4):
        zz = np.load(f'{OUT}/pass_{tag}_part{i}.npz'); d = {k: zz[k] for k in zz.files}
        P = d if P is None else {k: P[k] + d[k] for k in P}
    np.savez(mp, **P)
    for i in range(4): os.remove(f'{OUT}/pass_{tag}_part{i}.npz')
    os.remove(inp); log('pass done', tag, 'core_h so far', core_h()); return P

tF0 = I.target_F(sec, st0); ov_start = float(np.sum(sec.n * tF0 * st0['psi']))
P0 = run_pass('s2', f0, st0, [tF0]); S0, c0, Ov0, nr0 = I.analyse(P0)
c0 = c0[0]; res['pass0'] = dict(Ov=float(Ov0[0]), Ov_direct=ov_start, nr=nr0, c_norm2=float(np.linalg.norm(c0)), c_Sinv_norm=float(np.sqrt(c0 @ F.ridge_solve(S0, c0, RIDGE)[0])), tt=float(P0['tt'][0]), core_h=core_h()); save(); log('pass0', res['pass0'])

# ---------------------------------------------------------------- KNOWN 2: finite difference of Ov
if 'known2' not in res:
    rng = np.random.default_rng(11); u1 = c0 / np.linalg.norm(c0); u2 = rng.standard_normal(N * N); u2 /= np.linalg.norm(u2); out = []
    for lab, u in (('along_c', u1), ('random', u2)):
        ov = {}
        for sgn_ in (+1, -1): ov[sgn_] = I.overlap(sec, tF0, ctx.psi_raw(f0 + sgn_ * EPS_FD * u.reshape(N, N)))
        fd = (ov[1] - ov[-1]) / (2 * EPS_FD); an = float(c0 @ u)
        out.append(dict(dir=lab, fd=fd, analytic_c_dot_u=an, rel_err=abs(fd - an) / abs(an), grad_of_dist2_over_2=-an)); log('known2', out[-1])
    res['known2'] = dict(rows=out, core_h=core_h()); save()

# ---------------------------------------------------------------- (ii) two Gauss-Newton iterations
def stage(name, f, stt, S_, c_, ov_cur, tag_pass):
    """GN step from (f, pass moments); returns new f, new state, row."""
    d, mu, ev = I.gn_dir(S_, c_, ov_cur, RIDGE); pred = float(c_ @ d)        # linear-model gain of Ov ~ c.d / 2 ... recorded
    tau = 1.0
    for k in range(6):
        fn = f + tau * d.reshape(N, N); raw = ctx.psi_raw(fn); ovn = I.overlap(sec, tF0, raw)
        log(name, 'tau', tau, 'overlap', ovn, 'from', ov_cur)
        if ovn > ov_cur: break
        tau /= 2
    stn = ctx.state(fn, x0phi=stt['phi'], psi_raw=raw)
    row = dict(E_var_site=site(stn['E_var']), E_FN_site=site(stn['E_FN']), overlap=ovn, tau=tau, d_norm=float(np.linalg.norm(d)), ov_gain=ovn - ov_cur, fn_solve=stn['info'], core_h=core_h())
    return fn, stn, row

if 'it1' not in res:
    f1, st1, row = stage('it1', f0, st0, S0, c0, float(Ov0[0]), 'it1'); res['it1'] = row; save(); np.save(f'{OUT}/f1.npy', f1); np.save(f'{OUT}/psi1.npy', st1['psi']); np.save(f'{OUT}/phi1.npy', st1['phi']); log('it1', row)
else:
    f1 = np.load(f'{OUT}/f1.npy'); st1 = dict(psi=np.load(f'{OUT}/psi1.npy'), phi=np.load(f'{OUT}/phi1.npy')); st1['sqrt_nrm'] = float(np.sqrt(np.sum(sec.n * ctx.psi_raw(f1) ** 2)))
P1 = run_pass('it1', f1, st1, [tF0]); S1, c1, Ov1, _ = I.analyse(P1); c1 = c1[0]
res['it1'].update(c_norm2=float(np.linalg.norm(c1)), c_Sinv_norm=float(np.sqrt(c1 @ F.ridge_solve(S1, c1, RIDGE)[0])), Ov_pass=float(Ov1[0])); save()
if 'it2' not in res:
    f2, st2, row = stage('it2', f1, st1, S1, c1, float(Ov1[0]), 'it2'); res['it2'] = row; save(); np.save(f'{OUT}/f2.npy', f2); np.save(f'{OUT}/psi2.npy', st2['psi']); log('it2', row)
else:
    f2 = np.load(f'{OUT}/f2.npy'); st2 = dict(psi=np.load(f'{OUT}/psi2.npy')); st2['sqrt_nrm'] = float(np.sqrt(np.sum(sec.n * ctx.psi_raw(f2) ** 2))); st2['phi'] = None
move = (res['it2']['E_FN_site'] - res['it1']['E_FN_site']) / E0fn
res['gate'] = dict(E_FN_it1_minus_start_over_start=(res['it1']['E_FN_site'] - E0fn) / E0fn, E_FN_it2_minus_it1_over_start=move, abs_move_over_start=abs(move), limit=1e-3, exceeds=bool(abs(move) > 1e-3)); save(); log('GATE', res['gate'])
P2 = run_pass('it2', f2, st2, [tF0]); S2, c2, Ov2, _ = I.analyse(P2); c2 = c2[0]
res['it2'].update(c_norm2=float(np.linalg.norm(c2)), c_Sinv_norm=float(np.sqrt(c2 @ F.ridge_solve(S2, c2, RIDGE)[0])), Ov_pass=float(Ov2[0])); res['core_h_total'] = core_h(); save()
log('IMITATION6 DONE', json.dumps(res['gate']), 'core_h', core_h())
