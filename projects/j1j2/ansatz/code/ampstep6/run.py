"""run.py STATE DAT OUT RUNDIR  (STATE in A, PA, PP): exact 6x6 amplitude-only steps at fixed signs (see amplib.py).
 A  = stored RBM+PP net rpT4_sr2_17164867 (simple projection) as symK_6x6 evaluated it (DAT/logpsi_A.npy, guide Re psi)
 PA = P A (A1 projection over the 8 point ops of the same function)       PP = pair product alone (DAT/logpsi_PP.npy)
 arms: start | arm1 iterate psi <- sign(psi)|phi[psi]| | arm2 one line step along the true gradient (c = 3, 8) | arm3 surrogate D, c = 3, 8: cosine, step, iteration
Per-arm core-hour allotments (BUDGET_CH env, total per process); results appended to RUNDIR/amp_<STATE>.json after every step.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S, amplib as AL, jastrow as J
STATE, DAT, OUT, RUNDIR = sys.argv[1:5]
NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); BUDGET = float(os.environ.get('BUDGET_CH', '140'))
STEPS = int(os.environ.get('MAXSTEPS', '30')); STOPFRAC = 0.01
T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS', STATE, *a, flush=True)
def ch(): return (time.time() - T0) / 3600.0 * NT            # core-hours used by this process (wall x threads)
REC = {'A': dict(E_FN=6.074628265641103e-05, tag='A'), 'PA': dict(E_FN=3.52494376767925e-05, tag='A'), 'PP': dict(E_FN=8.988103696131826e-05, tag='PP')}[STATE]
res = dict(state=STATE, threads=NT, budget_core_h=BUDGET, arms={})
jp = f'{RUNDIR}/amp_{STATE}.json'
def dump(): res['core_h_used'] = ch(); json.dump(res, open(jp, 'w'), indent=1, default=float)
os.makedirs(OUT, exist_ok=True)

meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); gs = np.load(f'{DAT}/gs.npy')
indptr = np.load(f'{DAT}/indptr.npy'); d0 = np.load(f'{DAT}/d0.npy'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, indptr, idx, d0, meta['E0']); N = geo.N; E0 = sec.E0
amp = AL.Amp(sec, tol=1e-5, log=log)
site = lambda E: (E - E0) / N
TESTG = os.environ.get('TEST_GUIDE')      # 4x4 coverage run only: a guide vector on the reps, record check skipped
if TESTG: psi = np.load(TESTG)
else:
    l = np.load(f'{DAT}/logpsi_{REC["tag"]}.npy'); psi = np.exp(l - l.real.max()).real.copy(); del l
if STATE == 'PA' and not TESTG:
    pidx = np.load(f'{DAT}/pidx.npy', mmap_mode='r'); psi = S.project(np.asarray(pidx), S.CHARS['A1'], psi); del pidx
psi = amp.normed(psi); s0 = amp.signs(psi); log('psi ready', 'zeros', int(np.sum(psi == 0)))
res['exact_E0_total'] = E0

# ---------------------------------------------------------------- start
Ef, phi0, info = amp.solve(psi, tol=1e-7); Ev, _ = amp.evar_EL(psi)
res['start'] = dict(E_FN_site=site(Ef), E_var_site=site(Ev), solve=info, w_s_vs_exact=S.wrong_sign(sec, psi, gs), sign_disagree_exact_Born=S.sign_disagree(sec, psi, gs, gs),
                    record_E_FN_site=REC['E_FN'], diff_to_record=site(Ef) - REC['E_FN'])
log('start', res['start']); dump()
assert TESTG or abs(site(Ef) - REC['E_FN']) < 2e-8, 'start E_FN does not reproduce the symK_6x6 record'
E_start = site(Ef); err0 = E_start                       # error above exact, per site
SD0 = res['start']['sign_disagree_exact_Born']

def check_signs(q, name):
    assert np.array_equal(amp.signs(q), s0), f'{name}: signs changed'
    sd = S.sign_disagree(sec, q, gs, gs); assert abs(sd - SD0) < 1e-15, (sd, SD0); return sd

def save(q, name): np.save(f'{OUT}/psi_{STATE}_{name}.npy', q)

# ---------------------------------------------------------------- arm 1: psi <- sign(psi)|phi|
def arm1(allot):
    a = dict(path=[], stop=None); res['arms']['arm1_fixed_node_iteration'] = a
    q = psi; E = Ef; phi = phi0; t_arm = ch()
    a['path'].append(dict(step=0, E_FN_site=site(E), E_var_site=site(Ev)))
    for k in range(1, STEPS + 1):
        if ch() - t_arm > allot: a['stop'] = 'budget'; break
        qn = s0 * np.maximum(np.abs(phi), 1e-30); qn = amp.normed(qn)
        En, phin, inf = amp.solve(qn, x0phi=phi); Evn, _ = amp.evar_EL(qn)
        a['path'].append(dict(step=k, E_FN_site=site(En), E_var_site=site(Evn), matvecs=inf['matvecs'], core_h=ch()))
        log('arm1', a['path'][-1]); dump()
        gain = E - En; q, phi, E_prev, E = qn, phin, E, En
        if gain < 0: a['violations'] = a.get('violations', 0) + 1
        if gain < STOPFRAC * (E_prev - E0): a['stop'] = 'saturated'; break
    else: a['stop'] = 'max_steps'
    sd = check_signs(q, 'arm1'); a.update(final_E_FN_site=site(E), removed_share=(E_start - site(E)) / err0, sign_disagree_final=sd, sign_disagree_start=SD0, core_h=ch() - t_arm)
    save(q, 'arm1'); dump(); log('arm1 final', {k: v for k, v in a.items() if k != 'path'})

# ---------------------------------------------------------------- arm 2: one line step along the true gradient
def arm2(allot):
    out = {}; res['arms']['arm2_true_gradient_line_step'] = out
    g = amp.g_true(psi, phi0)
    for c in (3.0, 8.0):
        t = amp.direction(psi, g, c); lr = amp.line(psi, t, Ef, phi0, 0.05, maxev=5, tag=f'arm2 c{c:g}')
        out[f'c{c:g}'] = dict(eta=lr['eta'], E_FN_site=site(lr['E']), removed_share=(E_start - site(lr['E'])) / err0, evals=lr['evals'], slope0=lr['slope0'])
        if lr['psi'] is not None: check_signs(lr['psi'], 'arm2'); save(lr['psi'], f'arm2_c{c:g}')
        log('arm2', c, out[f'c{c:g}']); dump()
        del t, lr

# ---------------------------------------------------------------- arm 3: surrogate D
def arm3(c, allot):
    key = f'arm3_surrogate_c{c:g}'; a = dict(path=[], stop=None); res['arms'][key] = a
    q = psi; E = Ef; phi = phi0; t_arm = ch(); eta = 0.05
    for k in range(1, STEPS + 1):
        if ch() - t_arm > allot: a['stop'] = 'budget'; break
        Ev_q, EL = amp.evar_EL(q); D = amp.D_sur(q, EL); del EL; g = amp.g_true(q, phi)
        cosu = amp.cos_born(q, D, g, None); cos3 = amp.cos_born(q, D, g, 3.0); cos8 = amp.cos_born(q, D, g, 8.0)
        t = amp.direction(q, D, c); del D, g
        lr = amp.line(q, t, E, phi, eta, maxev=4, tag=f'arm3 c{c:g} step{k}'); del t
        rec = dict(step=k, cos_born_unclipped=cosu, cos_born_clip3=cos3, cos_born_clip8=cos8, E_FN_before_site=site(E), E_var_before_site=site(Ev_q), slope0=lr['slope0'], evals=lr['evals'], core_h=ch())
        if lr['psi'] is None:
            rec['accepted'] = False; a['path'].append(rec); a['stop'] = 'no_descent'; log('arm3', c, rec); dump(); break
        gain = E - lr['E']; q = lr['psi']; phi = lr['phi']; E_prev = E; E = lr['E']; eta = lr['eta']
        Evn, _ = amp.evar_EL(q)
        rec.update(accepted=True, eta=eta, E_FN_site=site(E), E_var_site=site(Evn)); a['path'].append(rec); log('arm3', c, rec); dump()
        if gain < STOPFRAC * (E_prev - E0): a['stop'] = 'saturated'; break
    else: a['stop'] = 'max_steps'
    sd = check_signs(q, key); Evf, _ = amp.evar_EL(q)
    a.update(final_E_FN_site=site(E), final_E_var_site=site(Evf), removed_share=(E_start - site(E)) / err0, sign_disagree_final=sd, sign_disagree_start=SD0, core_h=ch() - t_arm,
             first_step_removed_share=((E_start - a['path'][0]['E_FN_site']) / err0 if a['path'] and a['path'][0].get('accepted') else 0.0))
    save(q, key); dump(); log(key, 'final', {k: v for k, v in a.items() if k != 'path'})

# ---------------------------------------------------------------- run
only = os.environ.get('ARMS', 'arm2,arm1,arm3c3,arm3c8').split(',')
B = BUDGET
if 'arm2' in only: arm2(0.06 * B)
if 'arm1' in only: arm1(0.28 * B)
if 'arm3c3' in only: arm3(3.0, 0.31 * B)
if 'arm3c8' in only: arm3(8.0, 0.31 * B)

# ---------------------------------------------------------------- Jastrow R^2 of ln(psi_final/psi_start) for the finals
names = [k for k in ('arm1', 'arm3_surrogate_c3', 'arm3_surrogate_c8') if os.path.exists(f'{OUT}/psi_{STATE}_{k}.npy')]
ls = np.log(np.abs(psi))
ys = [np.log(np.abs(np.load(f'{OUT}/psi_{STATE}_{k}.npy'))) - ls for k in names]
fits = J.fit(geo, np.asarray(R), n, psi, ys, log=log)
res['jastrow_R2'] = {k: dict(R2=f['R2'], born_rms_log_ratio=f['born_rms_y'], ncorr=f['ncorr']) for k, f in zip(names, fits)}
log('jastrow', res['jastrow_R2']); res['done'] = True; dump(); log('DONE')
