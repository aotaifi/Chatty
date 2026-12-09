"""copy6.py: SAMPLED repeated-copy test of sums of fully projected pair products on 6x6 (J2 = 0.5), graded EXACTLY on the 15.8M-rep tables
(FN-lead decision 2026-12-09; amp-lead decision on T after the symmetry finding: pa start kept, T0 = 5).

Start psi_0: the optimised pa d-wave pair product of pp6_exact (theta_pa_dwave.npy), table vector /scratch/a/A.Otaifi/pp6_exact_data/v_r0.npy
(cross-checked here against the 576-image sum on 2000 reps). psi_f is a character of translations x C2 x spin flip only (NOT of C4 or the
reflections), so H psi_0 = -27 psi_0 - 18 sum_c J_c P psi_{f^{b_c}} over the 4 bond classes c = J1x, J1y, J2(1,1), J2(1,-1): round 1 is
EXACTLY 5 terms (T0 = 5) with coefficients (1 - a(27 + E), -18 a J_c).

Round k of an arm (stored psi_{k-1} normalised, exact table vector u):
  target t = u + a (H - E) u, a = optimal (2x2 Ritz in span{u, (H - E) u}, orbit-weighted), exact on the table;
  samples: Ns = 40000 T reps i.i.d. from p = 2/3 n_r (t_r^2 / |t|^2 + d_r^2 / |d|^2) / 2 + 1/3 n_r |t_r| / sum n|t|, d = t - u (control: no d term),
  weights w = count n_r / (Ns p_r);
  fit: T terms sum_t c_t P psi_{f_t} (f_t symmetric, 630 parameters each) by Levenberg-Marquardt on the weighted residual, c by least
  squares after every accepted step, gauge |phi_t|_w = 1; validation loss on an independent sample of Ns/4;
  grade: every term evaluated on all 15.8M reps (576 images each), stored psi_k = sum c_t (sampled c), exact E, kept share by energy
  (E_{k-1} - E_k) / (E_{k-1} - E(t)) and by norm 1 - |psi_k - t|^2 / |t - u|^2; FN energy (pp6_exact rounds.fn_task: bond_split + delta0,
  tol 1e-8); sign disagreement with the exact ground state by its Born weight, cure / spoil vs the previous stored state.
Arms: fixed5 (T = 5, rounds 1-3), fixed3 (T = 3, rounds 1-3), grow (round 1 = fixed5 round 1, then T = 6, 7), control (T fitted to the exact
ground state, T = 3, 5, 6, 7). FIXED stop rule: two consecutive rounds with kept share by energy < 0.3.
Subcommands:  known OUT DAT       exact known case (5 class terms graded on the table; broken: drop one class, 3-term J1/J2)
              arm OUT DAT ARM     run the arm's rounds (resumes from OUT/<arm>.json)
Each finished round appends one 'COPY TEST RESULT 6x6' line to delta_today.md (env DELTA, unset = no line).
"""
import os, sys, json, time
import numpy as np
import scipy.linalg as sla
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum6lib as S
L6 = S.L6
sys.path.insert(0, S.PP6)
import rounds as R6          # noqa: E402  (fn_task)

TH = '/project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/opt/theta_pa_dwave.npy'
V0 = '/scratch/a/A.Otaifi/pp6_exact_data/v_r0.npy'
RJ6 = '/project/theorie/a/A.Otaifi/runs/j1j2/pp6_exact/rounds/rounds.json'
E_OPT = -18.07281213885907
CLS = ['J1x', 'J1y', 'J2(1,1)', 'J2(1,-1)']
CB = [(0, 1), (0, 6), (0, 7), (0, 31)]           # one bond per class (vmc6.BONDS[0], [1], [72], [73])
JC = [1.0, 1.0, 0.5, 0.5]
T0 = time.time()


def log(m):
    print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)


def f_start():
    A, disp, cls, sg = L6.basis(L6.BCS['pa'])
    return L6.f_of(np.load(TH), A)


class Ctx:
    def __init__(self, OUT, DAT):
        self.OUT, self.DAT = OUT, DAT; os.makedirs(DAT, exist_ok=True)
        self.reps, amp, self.nrb = L6.load_sector(); self.D = len(self.reps)
        self.codes = self.reps.astype(np.uint64)
        self.amp = amp / np.sqrt(self.ip(amp, amp)); self.sa = np.where(self.amp >= 0, 1.0, -1.0)
        self.wa = self.nrb * self.amp ** 2
        self.H = L6.TableH(log=log)
        self.f0 = f_start()

    def ip(self, a, b):
        return float(np.dot(self.nrb * a, b))

    def nrm(self, a):
        return np.sqrt(self.ip(a, a))

    def E(self, u):
        return self.ip(u, self.H.apply(u)) / self.ip(u, u)

    def start(self):
        u = np.load(V0); u = u / self.nrm(u)
        rows = np.random.default_rng(7).choice(self.D, 2000, replace=False)
        w = S.values([self.f0], self.codes[rows])[:, 0]
        s = np.dot(w, u[rows]) / np.dot(u[rows], u[rows])
        chk = float(np.abs(w - s * u[rows]).max() / np.abs(w).max())
        return u, s, chk

    def step(self, u):
        """exact signed step on normalised u: t = u + a (H - E) u, a optimal."""
        Hu = self.H.apply(u); E = self.ip(u, Hu); w = Hu - E * u; Hw = self.H.apply(w)
        B = [u, w]; HB = [Hu, Hw]
        h2 = np.array([[self.ip(x, y) for y in HB] for x in B]); s2 = np.array([[self.ip(x, y) for y in B] for x in B])
        ev, V = sla.eigh(0.5 * (h2 + h2.T), s2); y = V[:, 0]; a = y[1] / y[0]
        t = u + a * w
        return t, float(a), float(E), float(self.E(t))

    def sign_metrics(self, v, prev=None):
        ov = self.ip(self.amp, v) / self.nrm(v)
        sv = np.where(v >= 0, 1.0, -1.0) * np.sign(ov); dis = sv != self.sa
        vn = v / self.nrm(v); own = self.nrb * vn ** 2
        m = dict(overlap=abs(ov), dis_gs_weight=float(self.wa[dis].sum()), dis_own_weight=float(own[dis].sum()))
        if prev is not None:
            pov = self.ip(self.amp, prev); pdis = (np.where(prev >= 0, 1.0, -1.0) * np.sign(pov)) != self.sa
            m.update(cure_gs_weight=float(self.wa[pdis & ~dis].sum()), spoil_gs_weight=float(self.wa[~pdis & dis].sum()))
        return m

    def fn(self, name, v):
        vf = f'{self.DAT}/v_{name}.npy'; np.save(vf, v / self.nrm(v))
        with mp.get_context('fork').Pool(1, maxtasksperchild=1) as pool:
            _, r = pool.apply(R6.fn_task, ((name, vf, self.OUT, False),))
        return r


# ------------------------------------------------------------------ sampled fit (Levenberg-Marquardt)
def draw(ctx, t, d, Ns, seed):
    rng = np.random.default_rng(seed)
    p = ctx.nrb * t ** 2 / ctx.ip(t, t)
    if d is not None: p = 0.5 * p + 0.5 * ctx.nrb * d ** 2 / ctx.ip(d, d)
    q = ctx.nrb * np.abs(t); p = (2.0 / 3.0) * p / p.sum() + (1.0 / 3.0) * q / q.sum()      # broadened: one third from n_r |t_r|
    p = p / p.sum()
    idx = rng.choice(ctx.D, Ns, p=p)
    u, cnt = np.unique(idx, return_counts=True)
    w = cnt * ctx.nrb[u] / (Ns * p[u])
    return u, w


def ls_c(Phi, t, w):
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(Phi * sw[:, None], t * sw, rcond=1e-13)
    return c


def fit(ctx, fs, t, d, T, Ns, seed, tag, maxit=40, wall=5400.0, ck=None):
    """LM on the sampled weighted residual. fs: initial (T, N, N). Returns dict(fs, c, train/val loss, history)."""
    idx, w = draw(ctx, t, d, Ns, seed); vidx, vw = draw(ctx, t, d, Ns // 4, seed + 1000)
    cs = ctx.codes[idx]; tt = t[idx]; tw = float(np.sum(w * tt ** 2))
    xs = np.array([S.f_to_x(f) for f in fs])
    if ck and os.path.exists(ck):
        z = np.load(ck); xs = z['xs']; log(f'fit {tag}: resumed from {ck} (it {int(z["it"])})')
    t1 = time.time()

    def phis(xs_):
        return S.values([S.x_to_f(x) for x in xs_], cs)

    def gauge(xs_, Phi):
        nr = np.sqrt((w[:, None] * Phi ** 2).sum(0))
        s = nr ** (-1.0 / 18.0)
        return xs_ * s[:, None], Phi / nr[None, :]

    Phi = phis(xs); xs, Phi = gauge(xs, Phi); c = ls_c(Phi, tt, w)
    loss = float(np.sum(w * (Phi @ c - tt) ** 2) / tw); lam = 1e-3; hist = [loss]
    log(f'PROGRESS fit {tag} T {T} samples {len(idx)} unique (Ns {Ns}) it 0 loss {loss:.4e} ({time.time() - t1:.0f}s)')
    nacc = 0; small = 0; it = 0
    while it < maxit and time.time() - t1 < wall:
        it += 1
        Js = []; Phi2 = np.empty_like(Phi)
        for k in range(T):
            v, J, ns = S.valjac(S.x_to_f(xs[k]), cs); Phi2[:, k] = v; Js.append(J)
        r = Phi2 @ c - tt; sw = np.sqrt(w)
        cols = [sw[:, None] * (c[k] * Js[k]) for k in range(T)] + [sw[:, None] * Phi2]
        Jm = np.concatenate(cols, 1); del cols
        JTJ = Jm.T @ Jm; g = Jm.T @ (sw * r); del Jm
        dg = np.diag(JTJ).copy(); dg[dg <= 0] = dg.max() * 1e-12
        ok = False
        for rej in range(8):
            Aq = JTJ + lam * np.diag(dg)
            try:
                step = -sla.solve(Aq, g, assume_a='pos')
            except Exception:
                step = -np.linalg.lstsq(Aq, g, rcond=None)[0]
            xn = xs + step[:T * S.NX].reshape(T, S.NX)
            Pn = phis(xn); cn = ls_c(Pn, tt, w)
            ln = float(np.sum(w * (Pn @ cn - tt) ** 2) / tw)
            if ln < loss:
                ok = True; break
            lam *= 5.0
        if not ok:
            log(f'fit {tag}: no step lowers the loss (lambda {lam:.1e}); stop'); break
        rel = (loss - ln) / loss
        xs, Phi = gauge(xn, Pn); c = ls_c(Phi, tt, w); loss = float(np.sum(w * (Phi @ c - tt) ** 2) / tw)
        lam = max(lam / 3.0, 1e-8); hist.append(loss); nacc += 1
        if ck: np.savez(ck + '.tmp.npz', xs=xs, it=it); os.replace(ck + '.tmp.npz', ck)
        log(f'PROGRESS fit {tag} T {T} it {it} loss {loss:.4e} rel_gain {rel:.2e} lambda {lam:.1e} ({time.time() - t1:.0f}s)')
        small = small + 1 if rel < 1e-3 else 0
        if small >= 3 or loss < 1e-14: break
    fsn = np.array([S.x_to_f(x) for x in xs])
    vt = t[vidx]; Pv = S.values(fsn, ctx.codes[vidx])
    vloss = float(np.sum(vw * (Pv @ c - vt) ** 2) / np.sum(vw * vt ** 2))
    dd = None if d is None else d[idx]
    out = dict(fs=fsn, c=c, train_loss=loss, val_loss=vloss, iters=it, hist=hist, n_unique=int(len(idx)), Ns=Ns, wall=time.time() - t1)
    if dd is not None:
        out['train_keep_norm'] = float(1 - np.sum(w * (Phi @ c - tt) ** 2) / np.sum(w * dd ** 2))
    log(f'fit {tag}: train loss {loss:.4e} val loss {vloss:.4e} ({it} it, {out["wall"]:.0f}s)')
    return out


# ------------------------------------------------------------------ known case (exact)
def known(OUT, DAT):
    ctx = Ctx(OUT, DAT); res = dict(start=TH)
    u, s, chk = ctx.start(); E_u = ctx.E(u)
    res.update(E_start=E_u, E_start_vs_opt=abs(E_u - E_OPT), v_r0_vs_576_rel=chk)
    log(f'start E {E_u:.12f} (opt {E_OPT}); v_r0 vs 576-image sum rel {chk:.1e}')
    t, a, E, Et = ctx.step(u)
    l1 = np.load('/scratch/a/A.Otaifi/pp6_exact_data/v_loop1.npy'); tn = t / ctx.nrm(t)
    res.update(a=a, E_target=Et, target_vs_loop1=float(min(np.abs(tn - l1).max(), np.abs(tn + l1).max())))
    log(f'round-1 target: a {a:+.6f} E {Et:.12f} rel {(Et - S.E0) / abs(S.E0):.4e}; vs pp6 loop1 vector {res["target_vs_loop1"]:.1e}')
    f0 = ctx.f0
    fs = [S.swap_f(f0, *b) for b in CB]
    Vb = S.values(fs, ctx.codes, log=log)                       # (D, 4)
    np.save(f'{DAT}/known_terms.npy', Vb)
    V = np.concatenate([(u * s)[:, None], Vb], 1)                 # psi_0 in the 576-sum normalisation
    d = t - u; dd = ctx.ip(d, d)

    def keep(cols, name):
        Vm = V[:, cols]; NV = ctx.nrb[:, None] * Vm
        c = np.linalg.solve(NV.T @ Vm, NV.T @ t); fitv = Vm @ c
        r2 = ctx.ip(fitv - t, fitv - t); Ef = ctx.E(fitv)
        k = dict(terms=[(['psi_f'] + CLS)[j] for j in cols], c=c.tolist(), keep_norm=1 - r2 / dd, keep_E=(E - Ef) / (E - Et), resid2_over_step2=r2 / dd)
        log(f'{name}: terms {k["terms"]} keep norm {k["keep_norm"]:.12f} keep E {k["keep_E"]:.12f} resid^2/step^2 {r2 / dd:.2e}')
        return k, c
    res['T5'], c5 = keep([0, 1, 2, 3, 4], 'KNOWN T0=5')
    pred = [(1 - a * (27 + E)) / s] + [-18 * a * J / s for J in JC]       # t = u + a(H-E)u with u = psi_0 / s
    res['T5']['c_predicted'] = pred; res['T5']['c_vs_pred'] = float(np.abs(np.array(pred) - c5).max() / np.abs(c5).max())
    log(f'coefficients vs (1 - a(27+E), -18 a J_c): max rel dev {res["T5"]["c_vs_pred"]:.1e}')
    res['broken'] = {}
    for j in range(4):
        res['broken'][f'drop_{CLS[j]}'] = keep([0] + [1 + i for i in range(4) if i != j], f'BROKEN drop {CLS[j]}')[0]
    res['broken']['3term_J1_J2'] = keep([0, 1, 3], 'BROKEN 3-term (J1x, J2(1,1))')[0]
    res['broken']['3term_J1x_J1y'] = keep([0, 1, 2], 'BROKEN 3-term (J1x, J1y)')[0]
    ok = res['T5']['resid2_over_step2'] < 1e-10 and res['T5']['c_vs_pred'] < 1e-8 and chk < 1e-10 and res['target_vs_loop1'] < 1e-8
    ok &= all(b['keep_norm'] < 1 - 1e-3 for b in res['broken'].values())
    res['PASS'] = bool(ok); res['sec'] = time.time() - T0
    json.dump(res, open(f'{OUT}/known.json', 'w'), indent=1, default=float)
    log('KNOWN6 ' + ('PASS' if ok else 'FAIL'))


# ------------------------------------------------------------------ arms
def bench():
    r = json.load(open(RJ6)); fn = r['fn']
    return {k: fn[f'loop{k}']['rel'] for k in range(1, 5)}, {k: fn[f'lan{k}' if k > 1 else 'loop1']['rel'] for k in range(1, 5)}


def delta_line(txt):
    p = os.environ.get('DELTA')
    if not p: return
    with open(p, 'a') as fh:
        fh.write(f'{time.strftime("%Y-%m-%d %H:%M")} FN-lead: COPY TEST RESULT 6x6 {txt}\n')


def arm(OUT, DAT, ARM):
    ctx = Ctx(OUT, DAT); JP = f'{OUT}/{ARM}.json'; NP_ = f'{OUT}/{ARM}.npz'
    res = json.load(open(JP)) if os.path.exists(JP) else dict(arm=ARM, rounds=[])
    store = dict(np.load(NP_)) if os.path.exists(NP_) else {}

    def save():
        res['sec_total'] = res.get('sec_total', 0); json.dump(res, open(JP + '.tmp', 'w'), indent=1, default=float); os.replace(JP + '.tmp', JP)
        np.savez(NP_ + '.tmp.npz', **store); os.replace(NP_ + '.tmp.npz', NP_)
    u0, s0, chk = ctx.start(); res['start'] = dict(E=ctx.E(u0), v_r0_vs_576_rel=chk)
    bl, bz = bench(); f0 = ctx.f0
    swaps = [S.swap_f(f0, *b) for b in CB]

    def noisy(fs, sc, rng):
        return np.array([f + sc * np.abs(f).max() * rng.standard_normal(f.shape) * (1 - np.eye(S.N)) for f in fs])

    def sym(f):
        return 0.5 * (f + f.T)

    def grade(fit_, T):
        V = S.values(fit_['fs'], ctx.codes, log=log)
        return V @ fit_['c'], V

    if ARM in ('control', 'control2'):
        # control2 = second independent start (FN-lead 20:59): other classes / 20% noise / J2-swap new terms, other seeds and samples
        alt = ARM == 'control2'; Ts = [3, 5, 6, 7]
        for T in Ts:
            if any(r['T'] == T for r in res['rounds']): continue
            tr = time.time(); rng = np.random.default_rng([14 if alt else 4, T])
            if T == 3: init = noisy([f0, swaps[1], swaps[3]] if alt else [f0, swaps[0], swaps[2]], 0.2 if alt else 0.05, rng)
            elif T == 5: init = noisy([f0] + swaps, 0.2 if alt else 0.05, rng)
            else:
                prev = store[f'T{T - 1}_fs']; c = store[f'T{T - 1}_c']; lead = prev[np.argmax(np.abs(c))]
                ca, cb = (CB[2], CB[3]) if alt else (CB[0], CB[1])
                new = sym(S.swap_f(S.swap_f(lead, *ca), *cb)) + 0.02 * np.abs(lead).max() * rng.standard_normal(lead.shape) * (1 - np.eye(S.N))
                init = np.concatenate([prev, sym(new)[None]], 0)
            init = np.array([sym(f) for f in init])
            ft = fit(ctx, init, ctx.amp, None, T, 40000 * T, (900 if alt else 400) + T, f'{ARM}_T{T}', ck=f'{DAT}/ck_{ARM}_T{T}.npz')
            psi, V = grade(ft, T); psi_n = psi / ctx.nrm(psi); E = ctx.E(psi)
            c_ex = np.linalg.solve((ctx.nrb[:, None] * V).T @ V, (ctx.nrb[:, None] * V).T @ ctx.amp)
            ov_ex = ctx.ip(V @ c_ex, ctx.amp) / ctx.nrm(V @ c_ex)
            m = ctx.sign_metrics(psi_n); fnr = ctx.fn(f'{ARM}_T{T}', psi_n)
            row = dict(T=T, E=E, E_rel=(E - S.E0) / abs(S.E0), EFN=fnr['E'], EFN_rel=fnr['rel'], fn_res=fnr.get('res'), overlap_exactc=float(abs(ov_ex)),
                       fit={k: v for k, v in ft.items() if k not in ('fs', 'c')}, wall=time.time() - tr, **m)
            store[f'T{T}_fs'] = ft['fs']; store[f'T{T}_c'] = ft['c']; res['rounds'].append(row); save()
            log(f'PROGRESS {ARM} T {T} E rel {row["E_rel"]:.4e} FN rel {row["EFN_rel"]:.4e} overlap {m["overlap"]:.6f} dis {m["dis_gs_weight"]:.3e}')
            delta_line(f'{ARM} T {T}: {"second independent start; " if alt else ""}T pair products fitted on {ft["n_unique"]} samples to the exact ground state, graded exactly: E_var rel {row["E_rel"]:.3e}, '
                       f'FN rel {row["EFN_rel"]:.3e}, overlap {m["overlap"]:.6f}, sign disagreement (GS Born weight) {m["dis_gs_weight"]:.3e}; fit loss train {ft["train_loss"]:.3e} '
                       f'val {ft["val_loss"]:.3e}. Benchmarks FN: exact loop {bl[1]:.2e}/{bl[2]:.2e}/{bl[3]:.2e}, Lanczos {bz[1]:.2e}/{bz[2]:.2e}/{bz[3]:.2e} (rounds 1-3). '
                       f'Files: runs/j1j2/ppsum_6x6/{ARM}.json, fn_{ARM}_T{T}.json')
        log(f'ARM DONE {ARM}'); return

    nr = int(os.environ.get('MAXROUNDS', '3'))
    while len(res['rounds']) < nr:
        k = len(res['rounds']) + 1; tr = time.time()
        if ARM == 'fixed5' or (ARM == 'grow' and k == 1): T = 5
        elif ARM == 'fixed3': T = 3
        else: T = 5 + (k - 1)
        if k == 1:
            u = u0; Eprev = ctx.E(u); prev_v = u0
        else:
            u = np.load(f'{DAT}/v_{ARM}_r{k - 1}.npy'); Eprev = ctx.E(u); prev_v = u
        if ARM == 'grow' and k == 1:
            fj = json.load(open(f'{OUT}/fixed5.json')); fz = np.load(f'{OUT}/fixed5.npz')
            row = dict(fj['rounds'][0], note='= fixed5 round 1 (same target, same T)')
            store['r1_fs'] = fz['r1_fs']; store['r1_c'] = fz['r1_c']
            v1 = np.load(f'{DAT}/v_fixed5_r1.npy'); np.save(f'{DAT}/v_grow_r1.npy', v1)
            res['rounds'].append(row); save(); continue
        t, a, E, Et = ctx.step(u); d = t - u
        rng = np.random.default_rng([{'fixed5': 1, 'fixed3': 2, 'grow': 3}[ARM], k])
        if k == 1:
            init = noisy([f0] + swaps, 0.05, rng) if T == 5 else noisy([f0, swaps[0], swaps[2]], 0.05, rng)
        else:
            pf = store[f'r{k - 1}_fs']; pc = store[f'r{k - 1}_c']; o = np.argsort(-np.abs(pc)); pf = pf[o]
            if len(pf) >= T: init = pf[:T]
            else:
                lead = pf[0]
                new = S.swap_f(S.swap_f(lead, *CB[0]), *CB[1]) + 0.02 * np.abs(lead).max() * rng.standard_normal(lead.shape) * (1 - np.eye(S.N))
                init = np.concatenate([pf, sym(new)[None]], 0)
        init = np.array([sym(f) for f in init])
        log(f'PROGRESS {ARM} round {k} start: T {T}, a {a:+.5f}, E_prev rel {(E - S.E0) / abs(S.E0):.4e}, target rel {(Et - S.E0) / abs(S.E0):.4e}')
        ft = fit(ctx, init, t, d, T, 40000 * T, 100 * k + T, f'{ARM}_r{k}', ck=f'{DAT}/ck_{ARM}_r{k}.npz')
        psi, V = grade(ft, T); Ek = ctx.E(psi)
        r2 = ctx.ip(psi - t, psi - t); dd = ctx.ip(d, d)
        NV = ctx.nrb[:, None] * V; c_ex = np.linalg.solve(NV.T @ V, NV.T @ t); fe = V @ c_ex; Eex = ctx.E(fe)
        psi_n = psi / ctx.nrm(psi)
        if ctx.ip(ctx.amp, psi_n) < 0: psi_n = -psi_n
        np.save(f'{DAT}/v_{ARM}_r{k}.npy', psi_n)
        m = ctx.sign_metrics(psi_n, prev_v); fnr = ctx.fn(f'{ARM}_r{k}', psi_n)
        row = dict(round=k, T=T, a=a, E_prev=E, E_target=Et, E_target_rel=(Et - S.E0) / abs(S.E0), E=Ek, E_rel=(Ek - S.E0) / abs(S.E0),
                   keep_E=(E - Ek) / (E - Et), keep_norm=1 - r2 / dd, keep_E_exact_c=(E - Eex) / (E - Et), keep_norm_exact_c=1 - ctx.ip(fe - t, fe - t) / dd,
                   EFN=fnr['E'], EFN_rel=fnr['rel'], fn_res=fnr.get('res'), bench_loop_FN=bl.get(k), bench_lanczos_FN=bz.get(k),
                   fit={kk: v for kk, v in ft.items() if kk not in ('fs', 'c')}, wall=time.time() - tr, **m)
        store[f'r{k}_fs'] = ft['fs']; store[f'r{k}_c'] = ft['c']; res['rounds'].append(row); save()
        log(f'PROGRESS {ARM} round {k} T {T}: keep E {row["keep_E"]:.4f} keep norm {row["keep_norm"]:.4f} E rel {row["E_rel"]:.4e} FN rel {row["EFN_rel"]:.4e} '
            f'dis {m["dis_gs_weight"]:.3e} (wall {row["wall"]:.0f}s)')
        extra = ''
        if k == 1 and ARM in ('fixed5', 'fixed3'):
            extra = ('Start symmetry: the pa pair product is a character of translations x C2 (inversion) x spin flip only (not of C4 or the reflections); '
                     'no real pair product carries a C4v character in the A1 sector at 6x6, because C4 permutes the 18 up and 18 down fermions with sign -1 '
                     '(psi_f(Rx) = -psi_f(x) for any C4-symmetric real f, sign of f irrelevant at 18 pairs), so a C4-symmetric f projects to zero; '
                     'hence round 1 needs 1 + 4 bond classes (J1x, J1y, J2(1,1), J2(1,-1)) = 5 terms, not 3. ')
        delta_line(f'{ARM} round {k}: {extra}T {T}, kept share of the exact round gain {row["keep_E"]:.3f} by energy ({row["keep_norm"]:.3f} by norm; '
                   f'with exact-LS coefficients {row["keep_E_exact_c"]:.3f}); E_var rel {row["E_rel"]:.3e} (prev {(E - S.E0) / abs(S.E0):.3e}, exact round {row["E_target_rel"]:.3e}); '
                   f'FN rel {row["EFN_rel"]:.3e} vs benchmarks exact loop {bl.get(k, float("nan")):.2e}, Lanczos {bz.get(k, float("nan")):.2e}; '
                   f'sign disagreement (GS Born weight) {m["dis_gs_weight"]:.3e}, cure {m["cure_gs_weight"]:.2e} spoil {m["spoil_gs_weight"]:.2e}; '
                   f'fit on {ft["n_unique"]} samples, loss train {ft["train_loss"]:.2e} val {ft["val_loss"]:.2e}. Files: runs/j1j2/ppsum_6x6/{ARM}.json, fn_{ARM}_r{k}.json')
        if ARM.startswith('fixed') and k >= 2 and row['keep_E'] < 0.3 and res['rounds'][-2]['keep_E'] < 0.3:
            res['stopped'] = f'stop rule after round {k}'; save(); log(f'{ARM}: STOP RULE (two rounds < 0.3)'); break
    log(f'ARM DONE {ARM}')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'known': known(sys.argv[2], sys.argv[3])
    elif cmd == 'arm': arm(sys.argv[2], sys.argv[3], sys.argv[4])
