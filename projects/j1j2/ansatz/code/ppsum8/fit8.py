"""fit8.py: fit T symmetry-summed pair products to K's amplitudes on K's own Born rows at 8x8 (J2 = 0.5)
(FN-lead item 54c, 2026-12-10, via the amp lead; the 8x8 repeat of the 6x6 control arm, ppsum6/copy6.py 'control').

K = rb8_prod params_final (RBM x PP, translation x spin-flip projected), its Born rows and complex log amplitudes:
  runs/j1j2/pp8_pure/sign_r2/inputs/rows_K_born.npz (450,080 rows, 160 chains x 2813) and eval_K.npz (lnB_K, lnB_PP, EL_PP on the same rows).
Split by chain: train = chains with chain % 5 in {0, 1, 2} (96 chains), held out = the other 64 chains; every quoted number is on held-out rows,
errors by bootstrap over held-out chains (200 resamples; within-chain lag-1 correlation of PP/K measured 0.005).
Fit (as the 6x6 control): S = sum_t c_t P psi_{f_t} (ppsum8lib, 1024 images), weighted residual sum_i w_i (S_i - K_i)^2, w_i = 1/K_i^2
(K's Born rows: p ~ K^2), i.e. mean (S/K - 1)^2 = the sample infidelity after least-squares c; Levenberg-Marquardt over the T x 2016 upper
triangles + c, c by least squares after every accepted step, gauge |phi_t|_w = 1; maxit 40, stop after 3 iterations with relative gain < 1e-3.
Ns(T) = min(60000 T, all train rows) train rows (random subset, seed 400 + T).  Init (6x6 control): T = 1 the optimised pure pair product
f0 (pp8_pure/sym bc_aa, no noise); T = 3 f0 + bond swaps J1x, J2(1,1); T = 5 f0 + the four class swaps; noise 5% (T > 1); T > 5 grows from T - 1
(new term = J1x-J1y double swap of the leading term, 2% noise), as copy6 control.
Grade on held-out rows: R = S/K, infidelity 1 - (sum R)^2 / (n sum R^2); variational energy by reweighting E_S = sum R^2 E_L^S / sum R^2
(E_L^S from ppsum8lib.hpsi), ESS = (sum R^2)^2 / sum R^4; sign disagreement = fraction of K's rows (its Born weight) where sgn S != sgn K
(global sign by the overlap); relative to E_K = -31.9157865689746 +- 0.00099227 (r8x8_poor/consts/M1known/out/vmc_pooled.json).
Subcommands:
  known OUT DAT      known cases: (a) identity-image pure PP graded by this code = the stored lnB_PP / EL_PP numbers on the same rows (pipeline);
                     (b) T = 1 at zero fit steps: the 1024-image sum of the pure PP graded (its gap to K);  -> known.json
  fit OUT DAT T [--shuffle]   fit + grade; --shuffle: broken version, K's (log-amplitude, sign) permuted across rows (train and held-out
                     separately), weights unchanged; must give overlap ~ 0.  -> fit_T<T>[_shuffle].json/.npz, one delta line (env DELTA).
  Budget guard: env BUDGET_CORE_H (per fit) -> after the first LM iteration the projected core-h (iteration time x maxit + grade) is logged as
  'PROJECTION' and the fit stops with 'BUDGET STOP' if it exceeds the guard.
"""
import os, sys, json, time
import numpy as np
import scipy.linalg as sla
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum8lib as S

INP = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs'
PPF = f'{INP}/pp_params_final.npz'
E_K = -31.9157865689746; E_K_ERR = 0.0009922700341382985
E_PP_VMC = -31.782981881241973; E_PP_VMC_ERR = 0.0013207381329608213
CB = [(0, 1), (0, 8), (0, 9), (0, 57)]          # one bond per class: J1x, J1y, J2(1,1), J2(1,-1) (site (1,-1) = 1 + 8*7)
CLS = ['J1x', 'J1y', 'J2(1,1)', 'J2(1,-1)']
T0 = time.time()
NCORE = int(os.environ.get('NUMBA_NUM_THREADS', '1'))


def log(m):
    print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)


def swap_f(f, a, b):
    p = np.arange(S.N); p[a], p[b] = b, a
    return f[np.ix_(p, p)]


def sym(f):
    g = 0.5 * (f + f.T); np.fill_diagonal(g, 0.0); return g


class Data:
    def __init__(self, shuffle=False):
        r = np.load(f'{INP}/rows_K_born.npz'); e = np.load(f'{INP}/eval_K.npz')
        assert (r['words'] == e['words']).all() and (r['chain'] == e['chain']).all()
        self.words = e['words'].astype(np.uint64); self.chain = e['chain']
        lk = e['lnB_K']; self.lam = lk.real.copy(); self.sK = np.where(np.cos(lk.imag) >= 0, 1.0, -1.0)
        self.lnPP = e['lnB_PP']; self.ELPP = e['EL_PP'].real
        self.m = float(np.median(self.lam))
        self.train = np.where(self.chain % 5 < 3)[0]; self.held = np.where(self.chain % 5 >= 3)[0]
        sm = int(os.environ.get('SMOKE', '0'))        # smoke test only: every k-th row of each set
        if sm: self.train = self.train[::sm]; self.held = self.held[::sm]
        self.shuffle = shuffle
        self.tlam = self.lam.copy(); self.tsK = self.sK.copy()       # target (log |t|, sgn t); = K unless shuffled
        if shuffle:
            rng = np.random.default_rng(99)
            for part in (self.train, self.held):
                p = rng.permutation(part); self.tlam[part] = self.lam[p]; self.tsK[part] = self.sK[p]

    def target(self, idx):
        """t_i and weights w_i = 1/K_i^2 (scaled by the median)."""
        return self.tsK[idx] * np.exp(self.tlam[idx] - self.m), np.exp(-2.0 * (self.lam[idx] - self.m))


def ls_c(Phi, t, w):
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(Phi * sw[:, None], t * sw, rcond=1e-13)
    return c


def fit(D, fs, T, Ns, seed, tag, maxit=40, wall=1e9, ck=None, chunk=16384, budget=None, dg_floor=1e-6, max_rej=20):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(D.train, min(Ns, len(D.train)), replace=False))
    cs = D.words[idx]; tt, w = D.target(idx); tw = float(np.sum(w * tt ** 2))
    xs = np.array([S.f_to_x(f) for f in fs]); it0 = 0
    if ck and os.path.exists(ck):
        z = np.load(ck); xs = z['xs']; it0 = int(z['it']); log(f'fit {tag}: resumed from {ck} (it {it0})')
    t1 = time.time()

    def phis(xs_):
        return S.values([S.x_to_f(x) for x in xs_], cs)

    def gauge(xs_, Phi):
        nr = np.sqrt((w[:, None] * Phi ** 2).sum(0))
        return xs_ * (nr ** (-1.0 / S.n))[:, None], Phi / nr[None, :]

    Phi = phis(xs); xs, Phi = gauge(xs, Phi); c = ls_c(Phi, tt, w)
    loss = float(np.sum(w * (Phi @ c - tt) ** 2) / tw); lam = 1e-3; hist = [loss]
    log(f'PROGRESS fit {tag} T {T} rows {len(idx)} it {it0} loss {loss:.4e} ({time.time() - t1:.0f}s)')
    small = 0; it = it0; P = T * S.NX + T; tim = {}
    while it < maxit and time.time() - t1 < wall:
        it += 1; ti = time.time()
        JTJ = np.zeros((P, P)); g = np.zeros(P); Phi2 = np.empty_like(Phi); tj = 0.0
        for a in range(0, len(idx), chunk):
            sl = slice(a, min(a + chunk, len(idx))); sw = np.sqrt(w[sl]); tq = time.time()
            Js = [];
            for k in range(T):
                v, J, ns = S.valjac(S.x_to_f(xs[k]), cs[sl]); Phi2[sl, k] = v; Js.append(J)
            tj += time.time() - tq
            r = Phi2[sl] @ c - tt[sl]
            Jm = np.concatenate([sw[:, None] * (c[k] * Js[k]) for k in range(T)] + [sw[:, None] * Phi2[sl]], 1); del Js
            JTJ += Jm.T @ Jm; g += Jm.T @ (sw * r); del Jm
        tim['jac'] = tj; tim['jac_and_normal'] = time.time() - ti
        dg = np.maximum(np.diag(JTJ), dg_floor * np.diag(JTJ).max())   # Marquardt scale with a floor: at the symmetric start some f_ij have ~0 sensitivity (diag 1e-30)
        ok = False; tl = time.time(); ntr = 0
        for rej in range(max_rej):
            Aq = JTJ + lam * np.diag(dg); ntr += 1
            try:
                step = -sla.solve(Aq, g, assume_a='pos')
            except Exception:
                step = -np.linalg.lstsq(Aq, g, rcond=None)[0]
            xn = xs + step[:T * S.NX].reshape(T, S.NX)
            ln = np.inf
            if np.all(np.isfinite(step)):
                Pn = phis(xn)
                if np.all(np.isfinite(Pn)):
                    try:
                        cn = ls_c(Pn, tt, w); ln = float(np.sum(w * (Pn @ cn - tt) ** 2) / tw)
                    except np.linalg.LinAlgError:
                        ln = np.inf
            if not np.isfinite(ln): log(f'fit {tag}: trial {rej} non-finite (step or values), lambda {lam:.1e} -> x5')
            if ln < loss:
                ok = True; break
            lam *= 5.0
        tim['line'] = time.time() - tl; tim['trials'] = ntr; tim['iter'] = time.time() - ti
        if it == it0 + 1:
            per_it = (tim['jac_and_normal'] + 2.0 * tim['line'] / ntr) * NCORE / 3600.0      # later iterations: ~2 trials (lambda adapts)
            proj = tim['iter'] * NCORE / 3600.0 + per_it * (maxit - it0 - 1)
            log(f'PROJECTION {tag} T {T} rows {len(idx)} cores {NCORE}: first iteration {tim["iter"]:.0f}s wall (jac {tim["jac"]:.0f}s, line search {tim["line"]:.0f}s '
                f'in {ntr} trials); later iterations at 2 trials {per_it:.2f} core-h; {maxit - it0} iterations -> {proj:.1f} core-h = {proj / 100:.2f} H100-h-eq (1 H100-h = 100 core-h)')
            if budget is not None and proj > budget:
                log(f'BUDGET STOP {tag}: projected {proj:.1f} core-h > guard {budget:.1f}'); return None
        if not ok:
            log(f'fit {tag}: no step lowers the loss (lambda {lam:.1e}); stop'); break
        rel = (loss - ln) / loss
        xs, Phi = gauge(xn, Pn); c = ls_c(Phi, tt, w); loss = float(np.sum(w * (Phi @ c - tt) ** 2) / tw)
        lam = max(lam / 3.0, 1e-8); hist.append(loss)
        if ck: np.savez(ck + '.tmp.npz', xs=xs, it=it); os.replace(ck + '.tmp.npz', ck)
        log(f'PROGRESS fit {tag} T {T} it {it} loss {loss:.4e} rel_gain {rel:.2e} lambda {lam:.1e} iter {tim["iter"]:.0f}s ({time.time() - t1:.0f}s)')
        small = small + 1 if rel < 1e-3 else 0
        if small >= 3 or loss < 1e-14: break
    fsn = np.array([S.x_to_f(x) for x in xs])
    return dict(fs=fsn, c=c, train_loss=loss, iters=it, hist=hist, n_rows=int(len(idx)), wall=time.time() - t1, timing_last=tim)


def boot(D, idx, fn, nb=200, seed=11):
    ch = D.chain[idx]; u = np.unique(ch); grp = [np.where(ch == q)[0] for q in u]; rng = np.random.default_rng(seed)
    return np.std([fn(np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))])) for _ in range(nb)])


def metrics(D, idx, P, EL=None):
    """R = S/t on rows idx (t = target, weights 1/K^2): infidelity, sign disagreement, reweighted energy."""
    t, w = D.target(idx)
    # overlap with the target under K's Born measure: <t|S> ~ mean(w t S), <t|t> ~ mean(w t^2), <S|S> ~ mean(w S^2)
    def inf(s):
        a = np.sum(w[s] * t[s] * P[s]); b = np.sum(w[s] * t[s] ** 2); cc = np.sum(w[s] * P[s] ** 2)
        return 1.0 - a * a / (b * cc)
    loc = np.arange(len(idx))
    ov_sign = np.sign(np.sum(w * t * P))
    dis = (np.sign(P) * ov_sign != np.sign(t))
    m = dict(n=int(len(idx)), infidelity=float(inf(loc)), infidelity_err=float(boot(D, idx, inf)),
             sign_dis=float(dis.mean()), sign_dis_err=float(boot(D, idx, lambda s: dis[s].mean())))
    if EL is not None:
        q = w * P ** 2                 # |S|^2 / |K|^2 up to a constant
        def en(s): return np.sum(q[s] * EL[s]) / np.sum(q[s])
        E = float(en(loc)); Ee = float(boot(D, idx, en))
        m.update(E=E, E_err=Ee, ESS=float(q.sum() ** 2 / np.sum(q ** 2)), max_weight_share=float(q.max() / q.sum()),
                 E_rel=(E - E_K) / abs(E_K), E_rel_err=float(np.hypot(Ee, E_K_ERR) / abs(E_K)), E_rel_err_boot_only=Ee / abs(E_K))
    return m


def grade(D, fs, c, idx, img=None, fl=None, inv=None, tag=''):
    if img is None:
        P, H, ns = S.hpsi(fs, c, D.words[idx], log=log)
    else:
        fs = np.ascontiguousarray(np.asarray(fs, np.float64).reshape(-1, S.N, S.N)); P = np.empty(len(idx)); H = np.empty(len(idx)); ns = 0
        for a in range(0, len(idx), 20000):
            p, h, s_ = S.pp_hpsi(fs, np.asarray(c, float), D.words[idx[a:a + 20000]], img, fl, inv, S.BI, S.BJ, S.JB); P[a:a + 20000] = p; H[a:a + 20000] = h; ns += s_
    m = metrics(D, idx, P, H / P); m['nsing'] = int(ns)
    log(f'GRADE {tag}: ' + ', '.join(f'{k} {v:.6g}' if isinstance(v, float) else f'{k} {v}' for k, v in m.items()))
    return m, P, H


def delta_line(txt):
    p = os.environ.get('DELTA')
    if not p: return
    with open(p, 'a') as fh:
        fh.write(f'{time.strftime("%Y-%m-%d %H:%M")} FN-lead: COPY TEST RESULT 8x8 fitK {txt}\n')


def f0():
    return sym(np.array(np.load(PPF)['f']))


def known(OUT, DAT):
    D = Data(); res = dict(pp=PPF, n_train=int(len(D.train)), n_held=int(len(D.held)))
    f = f0(); hi = D.held
    # (a) pipeline: identity image only = the stored pure PP numbers on the same rows
    m_id, P, H = grade(D, [f], [1.0], hi, S.IMG[:1], S.FL[:1], S.INV[:1], tag='pure PP identity image')
    Pst = np.exp(D.lnPP[hi]).real; ELst = D.ELPP[hi]
    m_st = metrics(D, hi, Pst, ELst)
    res['identity_image'] = m_id; res['stored_lnB_PP'] = m_st
    res['identity_vs_stored_logamp'] = float(np.max(np.abs(np.log(np.abs(P)) - D.lnPP[hi].real)))
    res['identity_vs_stored_EL'] = float(np.max(np.abs(H / P - ELst)))
    res['identity_vs_stored_sign'] = int(np.sum(np.sign(P) != np.sign(Pst)))
    # (b) T = 1 at zero fit steps: the 1024-image sum of the pure PP
    m_sym, Ps, Hs = grade(D, [f], [1.0], hi, tag='T=1 zero steps (1024-image sum of the pure PP)')
    res['T1_zero_steps'] = m_sym
    ok = res['identity_vs_stored_logamp'] < 1e-9 and res['identity_vs_stored_EL'] < 1e-6 and res['identity_vs_stored_sign'] == 0
    ok &= abs(m_id['infidelity'] - m_st['infidelity']) < 1e-10 and abs(m_id['E'] - m_st['E']) < 1e-8
    res['PASS_pipeline'] = bool(ok); res['sec'] = time.time() - T0
    json.dump(res, open(f'{OUT}/known.json', 'w'), indent=1, default=float)
    log('KNOWN8 pipeline ' + ('PASS' if ok else 'FAIL'))


def init_fs(T, rng, store):
    f = f0(); sw = [sym(swap_f(f, *b)) for b in CB]
    noisy = lambda fs, sc: np.array([sym(g + sc * np.abs(g).max() * rng.standard_normal(g.shape)) for g in fs])
    if T == 1: return np.array([f])
    if T == 3: return noisy([f, sw[0], sw[2]], 0.05)
    if T == 5: return noisy([f] + sw, 0.05)
    prev, c = store(T - 1); lead = prev[np.argmax(np.abs(c))]
    new = sym(swap_f(swap_f(lead, *CB[0]), *CB[1])); new = sym(new + 0.02 * np.abs(lead).max() * rng.standard_normal(new.shape))
    return np.concatenate([prev, new[None]], 0)


def run_fit(OUT, DAT, T, shuffle=False):
    D = Data(shuffle); name = f'fit_T{T}' + ('_shuffle' if shuffle else '')
    maxit = int(os.environ.get('MAXIT', '10' if shuffle else '40'))
    budget = float(os.environ['BUDGET_CORE_H']) if os.environ.get('BUDGET_CORE_H') else None

    def store(Tp):
        z = np.load(f'{OUT}/fit_T{Tp}.npz'); return z['fs'], z['c']
    rng = np.random.default_rng([4, T])
    init = init_fs(T, rng, store)
    Ns = int(os.environ.get('NS_PER_T', '60000')) * T
    ft = fit(D, init, T, Ns, 400 + T + (50 if shuffle else 0), name, maxit=maxit, ck=f'{DAT}/ck_{name}.npz', budget=budget)
    if ft is None:
        json.dump(dict(T=T, budget_stop=True), open(f'{OUT}/{name}.json', 'w')); return
    np.savez(f'{OUT}/{name}.npz', fs=ft['fs'], c=ft['c'])
    tg = time.time()
    if shuffle:
        P = S.values(ft['fs'], D.words[D.held], log=log) @ ft['c']; m = metrics(D, D.held, P); m['overlap'] = float(np.sqrt(max(0.0, 1 - m['infidelity'])))
    else:
        m, P, H = grade(D, ft['fs'], ft['c'], D.held, tag=name)
    grade_core_h = (time.time() - tg) * NCORE / 3600
    fit_core_h = ft['wall'] * NCORE / 3600
    row = dict(T=T, shuffle=shuffle, held=m, fit={k: v for k, v in ft.items() if k not in ('fs', 'c')}, c=ft['c'].tolist(),
               dets_per_amplitude=T * S.NG, dets_K=128, cost_rel_K=T * S.NG / 128, fit_core_h=fit_core_h, grade_core_h=grade_core_h, cores=NCORE)
    json.dump(row, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float)
    if shuffle:
        delta_line(f'T=1 shuffled target (broken version): T 1 fitted ({ft["iters"]} it) to K\'s amplitudes permuted across rows; held-out overlap with '
                   f'the shuffled target {m["overlap"]:.3f} (infidelity {m["infidelity"]:.4f} +- {m["infidelity_err"]:.4f}), train loss {ft["train_loss"]:.4f}. '
                   f'Files: runs/j1j2/ppsum_8x8_fitK/{name}.json')
    else:
        ka = f'{OUT}/kA1_64k.json' if os.path.exists(f'{OUT}/kA1_64k.json') else f'{OUT}/kA1.json'; a1 = ''
        if os.path.exists(ka):
            k = json.load(open(ka)); wA = k['w_A1']; row['w_A1'] = wA; row['infidelity_to_K_A1'] = 1 - (1 - m['infidelity']) / wA
            a1 = (f' [K is not point-group symmetric: its A1 weight is {wA:.5f} +- {k["w_A1_err"]:.5f} ({os.path.basename(ka)}), so any fully symmetric sum has infidelity '
                  f'>= {1 - wA:.2e}; infidelity to K\'s A1 part {row["infidelity_to_K_A1"]:.2e}]')
            json.dump(row, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float)
        delta_line(f'T={T}: {T} symmetric pair products (1024 images each) fitted to K on {ft["n_rows"]} of K\'s Born rows ({ft["iters"]} LM it), graded on '
                   f'{m["n"]} held-out Born rows (64 chains): infidelity {m["infidelity"]:.3e} +- {m["infidelity_err"]:.1e} (train loss {ft["train_loss"]:.3e}); '
                   f'variational energy by reweighting on K\'s rows E {m["E"]:.5f} +- {m["E_err"]:.5f}, rel to E_K {m["E_rel"]:.3e} +- {m["E_rel_err"]:.1e} '
                   f'(ESS {m["ESS"]:.0f}); sign disagreement (K Born weight) {m["sign_dis"]:.3e} +- {m["sign_dis_err"]:.1e}; cost {T * S.NG} determinants (32x32) '
                   f'per amplitude = {T * S.NG / 128:.0f}x K (128); compute fit {fit_core_h:.0f} + grade {grade_core_h:.0f} core-h.{a1} '
                   f'Files: runs/j1j2/ppsum_8x8_fitK/{name}.json, {name}.npz')
    log(f'FIT DONE {name}')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'known': known(sys.argv[2], sys.argv[3])
    elif cmd == 'fit': run_fit(sys.argv[2], sys.argv[3], int(sys.argv[4]), '--shuffle' in sys.argv)
