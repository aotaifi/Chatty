#!/usr/bin/env python3
"""plant_flip.py: planted-flip known case for the lap-2 signed copy loss (STORAGE_PROBLEM.md 'LAP-2 SIGNED COPY LOSS (B), DESIGN' item (2),
'RELAXED COST OF A WRONG SIGN, RESULT'). 6x6 orbit tables, exact psi0 (phi = a = |psi0|, target t = sgn(psi0) |psi0|).
Planted copy psi_c(mu) = a s_t (1 - mu D), D = 2/mu* on a fixed row set R (2000 rows drawn from avg2's wrong set vs sgn psi0 with probability ~ walker weight n phi^2 a), else 0.
Per directed bond (x row, y partner), f = 1 - mu D, u = 1 - 2 mu/mu* the factor on R rows. Bond classes that matter: exactly one end in R (c0: x in R, y out; c1: x out, y in).
Loss (all sums EXACT over all orbit-table bonds; bond weight m = n_x/2 per directed entry, i.e. the physical undirected-bond sum; per site = /36):
  sign term   kappa 4|H| phi_wrong^2 softplus(-beta q)/beta   on target-kept bonds, wrong end = the R end (smaller f), q = s_t(x) s_t(y) psi_c(y)/psi_c(x)/|r_t|
  amp term    4 |H| phi_x phi_y sinh^2(lambda/2) * sigmoid(beta q)  on target-violating bonds (soft indicator 'copy violates too'), lambda = ln(r_c/r_t)
  margin variants: 'ratio' (the spec, q = f_y/f_x, orientation dependent) and 'product' (q = f_x f_y, symmetric in x <-> y; a variant, not the spec).
  weights variants: 'U' physical bond sum (m = n_x/2) and 'W' walker-law weights p_xy = (n_x phi_x^2 a_x / Z)(|H| a_y/a_x / S_x) (Z = sum n phi^2 a, S_x = sum_y |H| a_y/a_x).
Test 1: target t, start mu = mu* (R flipped), anneal beta 1 -> 20, must reach mu with no flips. Test 2: target t' = planted copy at mu*, start mu = 0, must reach R flipped.
  (in test 2 phi' = a stands in for the FN state of t' (spec item 1(b)); the margin of t'-bonds is q = sgn(f*_x f*_y) f_y/f_x, f* = factor of t').
Grading: F[t], F[psi_c(mu*)] with grade_gpu.py faithful, N_alpha0 (alpha 0 energy, per site, minus E0).
usage: plant_flip.py prep RUN | fit RUN | final RUN | gate RUN | smoke RUN"""
import os, sys, json, time, hashlib
sys.dont_write_bytecode = True
import numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
NS = 36; KAPPA = 0.7; MUSTAR = 1.0; NR = 2000
SD = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SC = f'{SD}/c6_plant'
PSI = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
S_AVG2 = f'{SD}/cycle2_ssign/S_avg2.npy'
CHI = f'{SD}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 24), b''): h.update(ch)
    return h.hexdigest()
CK = ['sk_U', 'sk_W', 'vi_U', 'vi_W', 'ka_U', 'ka_W', 'va_U', 'va_W']   # (t-kept, phi_R^2), (t-viol, phi_R^2), (t-kept, phi_x phi_y), (t-viol, phi_x phi_y), U / W weights; arrays of 2 classes
GL = {}
def _w(i0): return GL['work'](i0)

def load_base():
    import bond_split as BS
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert n.sum() == 9075135300
    z = np.load(PSI); amp = z['amp'].astype(np.float64); assert np.array_equal(z['orbit'].astype(np.float64), n) and abs(float(z['E0']) - BS.E0) < 1e-9; del z
    apsi = np.abs(amp); sg = np.sign(amp); assert (apsi > 0).all()
    ph = apsi / np.sqrt((n * apsi ** 2).sum())      # phi = a normalised, sum n phi^2 = 1
    return BS, n, D, apsi, sg, ph

def choose_R(n, ph, sg):
    S = np.load(S_AVG2).astype(np.float64); wpsi = n * ph ** 2
    d = S != sg; wrong = ~d if wpsi[d].sum() > 0.5 else d
    wk = n * ph ** 3; rng = np.random.default_rng(7); idx = np.nonzero(wrong)[0]
    p = wk[idx] / wk[idx].sum(); R = np.sort(rng.choice(idx, size=NR, replace=False, p=p))
    Rm = np.zeros(len(n), bool); Rm[R] = True
    return Rm, dict(n_wrong_avg2=int(wrong.sum()), wrong_born_weight=float(wpsi[wrong].sum()), wrong_walker_weight=float(wk[wrong].sum() / wk.sum()))

def make_work(BS, n, D, ph, sg, Rm, Z, R=16384):
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW
    def work(i0):
        i1 = min(D, i0 + R); tt_ = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = tt_ >= 0; tt = np.where(valid, tt_, 0)
        rr, kk = np.nonzero(valid); x = rr + i0; y = tt[rr, kk]; H = HW[kk]; nx = n[x]; px = ph[x]; py = ph[y]
        Sx = np.bincount(rr, weights=H * py / px, minlength=i1 - i0)          # S_x = sum_y |H| a_y/a_x over all partners of x
        pw = (nx * px ** 3 / Z) * (H * py / px) / Sx[rr]                       # walker-law probability of the directed bond
        rx = Rm[x]; ry = Rm[y]; mixed = rx != ry; kept = sg[x] * sg[y] < 0; cls = np.where(rx, 0, 1)
        pr = np.where(rx, px, py)                                              # phi at the R end
        out = {k: np.zeros(2) for k in CK}; m = 0.5 * nx
        for c in (0, 1):
            mc = mixed & (cls == c)
            for suf, wgt in (('U', m), ('W', pw)):
                for tag, sel, val in (('sk', kept, pr ** 2), ('vi', ~kept, pr ** 2), ('ka', kept, px * py), ('va', ~kept, px * py)):
                    out[f'{tag}_{suf}'][c] = float((wgt * 4 * H * val * (mc & sel)).sum())
        out['nbond_mixed_kept'] = int((mixed & kept).sum()); out['nbond_mixed_viol'] = int((mixed & ~kept).sum())
        return out
    return work

def merge(parts):
    tot = {}
    for p in parts:
        for k, v in p.items(): tot[k] = tot[k] + v if k in tot else v
    return tot

def prep(RUN, smoke=False):
    import multiprocessing as mp
    os.makedirs(RUN, exist_ok=True); os.makedirs(SC, exist_ok=True)
    BS, n, D, apsi, sg, ph = load_base(); Rm, rinfo = choose_R(n, ph, sg)
    Z = float((n * ph ** 3).sum()); wk = n * ph ** 3 / Z
    res = dict(job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename, status='PREP_RUNNING', D=D, NR=int(Rm.sum()), kappa=KAPPA, mustar=MUSTAR, R_info=rinfo,
               code_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), psi_md5=md5(PSI), avg2_md5=md5(S_AVG2),
               R_walker_weight=float(wk[Rm].sum()), R_born_weight=float((n * ph ** 2)[Rm].sum()), R_walker_weight_fraction_of_wrong=float(wk[Rm].sum() / max(rinfo['wrong_walker_weight'], 1e-300)),
               R_min_walker=float(wk[Rm].min()), R_max_walker=float(wk[Rm].max()))
    log(f'R: {Rm.sum()} rows, walker weight {res["R_walker_weight"]:.4e}, Born {res["R_born_weight"]:.4e}')
    work = make_work(BS, n, D, ph, sg, Rm, Z); GL['work'] = work; R = 16384
    chunks = list(range(0, D, R)); chunks = chunks[:8] if smoke else chunks
    ctx = mp.get_context('fork'); nproc = int(os.environ.get('SLURM_CPUS_PER_TASK', '4')); parts = []; t = time.time()
    with ctx.Pool(nproc) as pool:
        for i, o in enumerate(pool.imap(_w, chunks, chunksize=2)):
            parts.append(o)
            if i % 100 == 0: log(f'chunk {i}/{len(chunks)}')
            if len(parts) >= 100: parts = [merge(parts)]
    tot = merge(parts); res['stream_sec'] = time.time() - t; res['n_chunks'] = len(chunks)
    res['sums'] = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in tot.items()}
    if smoke: res['status'] = 'SMOKE'; json.dump(res, open(f'{RUN}/smoke.json', 'w'), indent=1); log(f'smoke {res["stream_sec"] / len(chunks):.2f} s/chunk wall, {nproc} procs, full {res["stream_sec"] / len(chunks) * ((D + R - 1) // R):.0f}s'); return
    # planted flips: tables for grading
    sc = sg.copy(); sc[Rm] = -sc[Rm]
    np.save(f'{SC}/sign_t.npy', sg.astype(np.int8)); np.save(f'{SC}/sign_copy.npy', sc.astype(np.int8)); np.save(f'{SC}/la_psi0.npy', np.log(apsi)); np.save(f'{SC}/R_mask.npy', Rm)
    res['tables'] = {k: md5(f'{SC}/{k}.npy') for k in ('sign_t', 'sign_copy', 'la_psi0')}
    GR = f'{RUN}/grades'; os.makedirs(GR, exist_ok=True)
    man = [dict(tag='known_a0_c0', out=f'{GR}/known_a0_c0.json', table=CHI, mode='faithful', known=dict(N=9.455100396454302e-07, rel=1e-08)),
           dict(tag='F_t', out=f'{GR}/F_t.json', table=f'{SC}/la_psi0.npy', sign=f'{SC}/sign_t.npy', mode='faithful'),
           dict(tag='F_copy', out=f'{GR}/F_copy.json', table=f'{SC}/la_psi0.npy', sign=f'{SC}/sign_copy.npy', mode='faithful')]
    json.dump(man, open(f'{RUN}/manifest.json', 'w'), indent=1)
    res['status'] = 'PREP_DONE'; json.dump(res, open(f'{RUN}/prep.json', 'w'), indent=1); log('PREP_DONE')

# ---------------------------------------------------------------- the loss on the class sums (jax, float64)
def make_loss(S, wt, test, margin):
    import jax, jax.numpy as jnp
    sk, vi, ka, va = [np.array(S[f'{t}_{wt}']) for t in ('sk', 'vi', 'ka', 'va')]
    if test == 1: Ssign, Samp, s0 = sk, va, 1.0           # target t: sign bonds = t-kept, amp bonds = t-violating
    else: Ssign, Samp, s0 = vi, ka, -1.0                  # target t': sign bonds = t'-kept = t-violating; amp bonds = t'-violating = t-kept
    Ssign = jnp.asarray(Ssign); Samp = jnp.asarray(Samp); norm = float(KAPPA * np.sum(Ssign))
    def parts(mu, beta):
        u = 1.0 - 2.0 * mu / MUSTAR
        r = jnp.stack([1.0 / u, u]) if margin == 'ratio' else jnp.stack([u, u])
        q = s0 * r; au = jnp.abs(u) + 1e-9
        sign = KAPPA * jnp.sum(Ssign * jnp.logaddexp(0.0, -beta * q) / beta)
        amp = jnp.sum(Samp * jax.nn.sigmoid(beta * q)) * (1.0 - au) ** 2 / (4.0 * au)
        return sign, amp
    def loss(mu, beta): s, a = parts(mu, beta); return (s + a) / norm
    def hard(mu):   # exact step loss: sign term where the copy violates a kept bond, amp term where both violate
        u = 1.0 - 2.0 * mu / MUSTAR; u = u if abs(u) > 1e-12 else 1e-12; r = [1.0 / u, u] if margin == 'ratio' else [u, u]; q = [s0 * x for x in r]; au = abs(u) + 1e-12
        sg_ = sum(float(Ssign[c]) * KAPPA * (q[c] < 0) for c in (0, 1)); am = sum(float(Samp[c]) * (q[c] > 0) for c in (0, 1)) * (1 - au) ** 2 / (4 * au)
        return sg_, am
    return loss, hard, norm, Ssign, Samp

def descend(loss, mu0, betas, steps=300, lr=0.1, clip=0.02):
    import jax
    g = jax.jit(jax.grad(loss, argnums=0)); mu = float(mu0); traj = [(float(betas[0]), mu, float(loss(mu, betas[0])))]
    for b in betas:
        for _ in range(steps):
            d = float(g(mu, b)); st = float(np.clip(-lr * d, -clip, clip)); mu += st
        traj.append((float(b), mu, float(loss(mu, b))))
    return mu, traj

def flips_stats(mu, Rm, ph, n, S):
    """Flipped set of the copy at mu (rows with 1 - mu D < 0) vs the planted R; weights: walker n phi^2 a, bond = target-kept boundary Born weight sum m 4|H| phi_R^2."""
    u = 1.0 - 2.0 * mu / MUSTAR; F_is_R = u < 0; wk = n * ph ** 3; wk = wk / wk.sum(); wR = float(wk[Rm].sum())
    bR = float(np.sum(S['sk_U'])); out = dict(mu=mu, u=u, flipped_rows=int(Rm.sum()) if F_is_R else 0, flipped_set='R' if F_is_R else 'empty')
    out['walker'] = dict(R_weight=wR, F_weight=wR if F_is_R else 0.0, tp_weight=wR if F_is_R else 0.0, precision=1.0 if F_is_R else None, recall=1.0 if F_is_R else 0.0)
    out['bond'] = dict(R_weight=bR, F_weight=bR if F_is_R else 0.0, precision=1.0 if F_is_R else None, recall=1.0 if F_is_R else 0.0)
    out['remaining_share_walker'] = 1.0 if F_is_R else 0.0; out['remaining_share_bond'] = 1.0 if F_is_R else 0.0
    return out

def fit(RUN):
    import jax; jax.config.update('jax_enable_x64', True); import jax.numpy as jnp
    cpu = jax.devices('cpu')[0]
    P = json.load(open(f'{RUN}/prep.json')); S = {k: np.array(v) if isinstance(v, list) else v for k, v in P['sums'].items()}
    BS, n, D, apsi, sg, ph = load_base(); Rm = np.load(f'{SC}/R_mask.npy')
    stages = [float(b) for b in np.geomspace(1.0, 20.0, 12)]; res = dict(status='FIT_RUNNING', stages=stages, steps_per_stage=300, lr=0.1, clip=0.02, runs={}, scan={})
    with jax.default_device(cpu):
        for margin in ('ratio', 'product'):
            for wt in ('U', 'W'):
                for test in (1, 2):
                    loss, hard, norm, Ssign, Samp = make_loss(S, wt, test, margin); mu0 = MUSTAR if test == 1 else 0.0
                    key = f'{margin}_{wt}_test{test}'; r = dict(margin=margin, weights=wt, test=test, norm_loss_per_site=norm / NS, mu_start=mu0)
                    grad0 = float(jax.grad(loss, argnums=0)(mu0, 1.0)); r['grad_at_start_beta1'] = grad0
                    for sched, betas in (('anneal', stages), ('fixed0.1', [0.1] * len(stages)), ('fixed20', [20.0] * len(stages))):
                        mu, traj = descend(loss, mu0, betas); st = flips_stats(mu, Rm, ph, n, S); st['traj'] = traj; st['loss_final_hard_per_site'] = [x / NS for x in hard(mu)]
                        if test == 1: st['pass'] = bool(st['remaining_share_walker'] <= 0.05 and st['remaining_share_bond'] <= 0.05)
                        else: st['pass'] = bool(st['walker']['precision'] is not None and st['walker']['precision'] >= 0.95 and st['walker']['recall'] >= 0.95)
                        r[sched] = st
                    mus = np.linspace(-0.5, 1.5, 201)
                    r['scan_mu'] = mus.tolist(); r['scan_loss_beta1'] = [float(loss(m, 1.0)) for m in mus]; r['scan_loss_beta20'] = [float(loss(m, 20.0)) for m in mus]
                    r['scan_hard_per_site'] = [[x / NS for x in hard(float(m))] for m in mus]
                    res['runs'][key] = r; log(f'{key}: grad0 {grad0:.3e}; anneal mu {r["anneal"]["mu"]:.4f} ({r["anneal"]["flipped_set"]}) pass {r["anneal"]["pass"]}; fixed0.1 mu {r["fixed0.1"]["mu"]:.4f} pass {r["fixed0.1"]["pass"]}; fixed20 mu {r["fixed20"]["mu"]:.4f}')
        # predicted copy loss at the planted copy mu* (target t): hard loss, U weights
        loss, hard, norm, Ssign, Samp = make_loss(S, 'U', 1, 'ratio'); hs, ha = hard(MUSTAR)
        res['predicted_copy_loss'] = dict(site_sign_kappa=hs / NS, site_amp=ha / NS, total_site=(hs + ha) / NS, P_born_site_kappa1=float(np.sum(S['sk_U'])) / NS, kappa=KAPPA,
                                         note='target t, copy at mu*: U weights, hard step; P_born = 4 sum m |H| phi_wrongend^2 over target-kept bonds with exactly one end in R (relaxcost definition)')
    res['status'] = 'FIT_DONE'; json.dump(res, open(f'{RUN}/fit.json', 'w'), indent=1); log('FIT_DONE')

def final(RUN):
    P = json.load(open(f'{RUN}/prep.json')); F = json.load(open(f'{RUN}/fit.json')); G = {k: json.load(open(f'{RUN}/grades/{k}.json')) for k in ('known_a0_c0', 'F_t', 'F_copy')}
    res = dict(status='FINAL', job=os.environ.get('SLURM_JOB_ID'), prep={k: v for k, v in P.items() if k != 'sums'}, fit_md5=md5(f'{RUN}/fit.json'), code_sha256=hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest())
    res['grades'] = {k: dict(status=v.get('status'), N=v.get('N'), N_alpha0=v.get('N_alpha0'), alpha=v.get('alpha'), known_rel=v.get('known_rel'), sign_md5=v.get('sign_md5')) for k, v in G.items()}
    ok = all(G[k].get('status') == 'DONE' for k in G)
    if ok:
        Ft = G['F_t']['N_alpha0']; Fc = G['F_copy']['N_alpha0']; meas = Fc - Ft; pc = F['predicted_copy_loss']
        res['measured'] = dict(F_t_site=Ft, F_copy_site=Fc, copy_loss_site=meas, note='N_alpha0 = (E_FN[alpha 0] - E0)/36 from grade_gpu faithful')
        res['predicted_vs_measured'] = dict(predicted_kappa_site=pc['total_site'], P_born_site=pc['P_born_site_kappa1'], measured_site=meas, measured_over_predicted=meas / pc['total_site'] if pc['total_site'] else None,
                                            measured_over_P_born=meas / pc['P_born_site_kappa1'] if pc['P_born_site_kappa1'] else None)
    res['fit_summary'] = {k: dict(grad0=r['grad_at_start_beta1'], anneal=dict(mu=r['anneal']['mu'], set=r['anneal']['flipped_set'], passed=r['anneal']['pass']), fixed0_1=dict(mu=r['fixed0.1']['mu'], set=r['fixed0.1']['flipped_set'], passed=r['fixed0.1']['pass']),
                                      fixed20=dict(mu=r['fixed20']['mu'], set=r['fixed20']['flipped_set'], passed=r['fixed20']['pass'])) for k, r in F['runs'].items()}
    res['status'] = 'DONE' if ok else 'GRADE_FAILED'
    json.dump(res, open(f'{RUN}/result.json', 'w'), indent=1, default=float); log('VERDICT_PLANT DONE' if ok else 'VERDICT_PLANT GRADE_FAILED')

def gate(RUN):
    ok = True; msgs = []
    def chk(name, cond, info=''):
        nonlocal ok; ok &= bool(cond); msgs.append(f'GATE {"PASS" if cond else "FAIL"} {name} {info}')
    d = json.load(open(f'{RUN}/result.json')); chk('status DONE', d['status'] == 'DONE', d['status'])
    F = json.load(open(f'{RUN}/fit.json')); P = json.load(open(f'{RUN}/prep.json')); R = F['runs']
    G = d['grades']; chk('grade_gpu known case (alpha 0, c 0 table) rel <= 1e-8', G['known_a0_c0']['known_rel'] is not None and G['known_a0_c0']['known_rel'] <= 1e-8, str(G['known_a0_c0']['known_rel']))
    chk('F[t] (exact psi0 under its own sign) ~ 0: |N_alpha0| < 1e-9 per site', abs(G['F_t']['N_alpha0']) < 1e-9, f'{G["F_t"]["N_alpha0"]:.3e}')
    chk('planted copy has a positive measured loss', d['measured']['copy_loss_site'] > 0, f'{d["measured"]["copy_loss_site"]:.4e}')
    chk('planted set: 2000 rows from the avg2 wrong set', P['NR'] == NR)
    sk = np.array(P['sums']['sk_U']); chk('class sums: both bond directions agree (detailed balance, rel 1e-6)', abs(sk[0] / sk[1] - 1) < 1e-6, f'{sk[0]:.6e} {sk[1]:.6e}')
    chk('exact hard loss at mu* = kappa x P_born (rel 1e-12)', abs(F['predicted_copy_loss']['site_sign_kappa'] / (KAPPA * F['predicted_copy_loss']['P_born_site_kappa1']) - 1) < 1e-12)
    # known case: copy = target (mu = 0, test 1): hard loss 0 ; broken: sign-flipped mixed weights not zero
    pr = R['ratio_U_test1']; i0 = int(np.argmin(np.abs(np.array(pr['scan_mu']) - 0.0)))
    chk('known: copy = target (mu = 0) has hard loss 0', sum(pr['scan_hard_per_site'][i0]) < 1e-20, str(pr['scan_hard_per_site'][i0]))
    i1 = int(np.argmin(np.abs(np.array(pr['scan_mu']) - MUSTAR)))
    chk('known: planted copy (mu = mu*) has hard loss > 0 (the check can fail)', sum(pr['scan_hard_per_site'][i1]) > 0)
    reg = 'ratio_U'   # registered primary: the spec margin, exact physical sums
    t1 = R[f'{reg}_test1']; t2 = R[f'{reg}_test2']
    chk(f'REGISTERED test 1 [{reg}, anneal]: flips undone', t1['anneal']['pass'], f'mu {t1["anneal"]["mu"]:.4f} set {t1["anneal"]["flipped_set"]}')
    chk(f'REGISTERED test 2 [{reg}, anneal]: R recovered >= 0.95', t2['anneal']['pass'], f'mu {t2["anneal"]["mu"]:.4f} set {t2["anneal"]["flipped_set"]}')
    chk(f'REGISTERED broken [{reg}, beta fixed 0.1] fails at least one test', (not t1['fixed0.1']['pass']) or (not t2['fixed0.1']['pass']), f't1 {t1["fixed0.1"]["pass"]} t2 {t2["fixed0.1"]["pass"]}')
    for k, r in R.items(): msgs.append(f'GATE INFO {k}: grad0 {r["grad_at_start_beta1"]:.2e}; anneal mu {r["anneal"]["mu"]:.4f} {r["anneal"]["flipped_set"]} pass {r["anneal"]["pass"]}; beta0.1 mu {r["fixed0.1"]["mu"]:.4f} pass {r["fixed0.1"]["pass"]}; beta20 mu {r["fixed20"]["mu"]:.4f} pass {r["fixed20"]["pass"]}')
    pv = d['predicted_vs_measured']; msgs.append(f'GATE INFO copy loss per site: predicted kappa 0.7 {pv["predicted_kappa_site"]:.4e}, P_born {pv["P_born_site"]:.4e}, measured {pv["measured_site"]:.4e}, measured/predicted {pv["measured_over_predicted"]:.3f}')
    print('\n'.join(msgs)); print('GATE ' + ('ALL PASS' if ok else 'FAILED')); sys.exit(0 if ok else 1)

if __name__ == '__main__':
    cmd = sys.argv[1]
    {'prep': prep, 'fit': fit, 'final': final, 'gate': gate, 'smoke': lambda r: prep(r, True)}[cmd](sys.argv[2])
