"""ws8rnd.py: WHOLE-STATE LOOP 8x8, round k >= 2 (start = the stored state of round k-1, a 1024-image symmetric pair product; target t = (1 + alpha (H - E)) e^{c f_J} psi_start).
usage: ws8rnd.py OUT DAT TAG START_NPZ [--E E_START] [--EP EP] [--alpha-from choice.json] [--known k0|brk] [--stages N] [--its K] [--phase prep|joint|loop|all]
 prep : Born rows of the start state (fresh pool for the (alpha, c) choice, NPOOLW walkers; fit component 0, NW walkers x NS rows) via 1024-image walkers on the task pool.
 joint: (alpha, c) chosen jointly on the fresh pool by the variational energy of t (table of one-hop data at x and every neighbour, 1024 images, pool op joint2); c > 0 is taken only if it
        is lower than c = 0 by 3 sigma (paired bootstrap over walkers; rule changed from 2 sigma after the first r2 pool showed -2.0 sigma for c = 0.8: noise level), else c = 0.  Writes OUT/choice_<TAG>.json: alpha, c, E_var[start], E_var[t] (the pool variational energy of the exact target).
 loop : mixture rows = Born rows of the start state (component 0, fixed) + Born rows of the current fitted state phi (component 1, refreshed per stage); the |t|^2 component is NOT used here
        (t = (1 + alpha(E_L - E)) psi, a bounded polynomial of E_L: ESS of t^2/q is measured and reported; sampling |t|^2 at 1024 images would cost ~350 core-h).  MBAR (ratio estimator
        from the overlaps of the two densities on all rows) normalisations, w = 1/q scaled to median 1; 15% of walkers held out per stage; infidelity loss, LM fit (ws8lm, damping floor).
 final: fresh held-out set (fresh Born walkers of the start and of the final state), I_k, D_k (mixture and analytic), ESS, E_own, residual report, sign disagreement with K.
Writes OUT/loop_<TAG>.json / .npz (f, c)."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
import ppsum8lib as S
import fit8 as F
import ws8be, ws8lm
import ws8fit as FIT
BE = ws8be.backend(); log = W.log
NW = int(os.environ.get('NW', '1024')); NS = int(os.environ.get('NS', '32')); THIN = 4; BURN0 = int(os.environ.get('BURN0', '100')); BURN = int(os.environ.get('BURN', '40'))
NPOOLW = int(os.environ.get('NPOOLW', '1024')); NPOOLS = int(os.environ.get('NPOOLS', '16')); NC = int(os.environ.get('NUMBA_NUM_THREADS', '1'))
SCALES = [round(x, 3) for x in np.arange(0.2, 2.001, 0.05)]; CS = [0.0, 0.2, 0.4, 0.8, 1.0, 1.3, 2.0]


def sample_rows(f, c, start, nburn, nsamp, rng):
    cur = np.array(start, np.uint64); nw = len(cur); cur, acc, dr = BE.walk(f, c, cur, nburn, rng); log(f'sample: burn {nburn} sweeps acc {acc:.3f} drift {dr:.1e}')
    rows = []; gid = []
    for s in range(nsamp):
        cur, acc, dr = BE.walk(f, c, cur, THIN, rng); rows.append(cur.copy()); gid.append(np.arange(nw))
    return np.concatenate(rows), np.concatenate(gid), cur


def starts(rng, n):
    w0, c0 = W.pool_rows(); sel = rng.choice(np.arange(len(w0)), n, replace=False); return w0[sel]


def get_rows(DAT, name, f, c, nw, ns, nburn, rng):
    p = f'{DAT}/{name}.npz'
    if os.path.exists(p): z = np.load(p); return z['rows'], z['gid']
    r, g, _ = sample_rows(f, c, starts(rng, nw), nburn, ns, rng); np.savez(p, rows=r, gid=g); return r, g


def tvals(f, words, alpha, E, c, EP):
    if c == 0.0:
        P, H = BE.hpsi(f, 1.0, words); return P, H, P + alpha * (H - E * P)
    q = BE.quantF(f, words); return q['psi'], q['h'], (q['psi'] + alpha * (q['h'] - E * q['psi'])) * np.exp(W.add_of(q, c, EP))


def joint(OUT, DAT, tag, f1, alpha0, E, EP, words, gid):
    """(alpha, c) on the pool rows: variational energy of t over the Born rows of the start."""
    import ws8pool as PL
    pl = PL.Pool(os.environ['WS_POOL'], log=log); keys = [(c, s) for c in CS for s in SCALES]
    r = pl.map('joint2', [(dict(alpha=alpha0, E=E, EP=EP, scales=SCALES, cs=CS), dict(f=f1, codes=words[a:b])) for a, b in ws8be.chunks(len(words), 48)], tag=' joint2')
    num = np.concatenate([x['num'] for x in r]); den = np.concatenate([x['den'] for x in r]); cur = {k: (num[:, i], den[:, i]) for i, k in enumerate(keys)}
    h = np.concatenate([x['h'] for x in r]); p = np.concatenate([x['psi'] for x in r]); el = h / p
    u = np.unique(gid); grp = [np.where(gid == q)[0] for q in u]; rng = np.random.default_rng(3); bidx = [np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(60)]
    E_of = lambda key, idx=None: cur[key][0].sum() / cur[key][1].sum() if idx is None else cur[key][0][idx].sum() / cur[key][1][idx].sum()
    best = {}
    for c in CS:
        v = np.array([E_of((c, s)) for s in SCALES]); i = min(max(int(np.argmin(v)), 1), len(SCALES) - 2); co = np.polyfit(SCALES[i - 1:i + 2], v[i - 1:i + 2], 2)
        so = float(-co[1] / (2 * co[0])) if co[0] > 0 else float(SCALES[int(np.argmin(v))]); so = min(max(so, SCALES[0]), SCALES[-1]); best[c] = so
    # energy of each c at its own optimum scale, with paired bootstrap difference to c = 0 (each at its optimum scale of the full sample)
    def E_at(c, idx=None): s = min(SCALES, key=lambda x: abs(x - best[c])); return E_of((c, s), idx)
    E0 = E_at(0.0); E0b = np.array([E_at(0.0, bi) for bi in bidx]); tab = {}
    for c in CS:
        e = E_at(c); eb = np.array([E_at(c, bi) for bi in bidx]); tab[str(c)] = dict(s_opt=best[c], alpha_opt=best[c] * alpha0, E=e, rel_K_FN=(e - W.K_FN) / abs(W.K_FN), diff_to_c0=(e - E0) / abs(W.K_FN), diff_err=float((eb - E0b).std() / abs(W.K_FN)), diff_sigma=float((e - E0) / max(1e-12, (eb - E0b).std())))
    cstar = 0.0
    for c in CS[1:]:
        if tab[str(c)]['diff_sigma'] < -3.0 and tab[str(c)]['E'] < tab[str(cstar)]['E']: cstar = c
    s_star = best[cstar]; alpha = s_star * alpha0
    # s_opt error at the chosen c (bootstrap)
    sb = []
    for bi in bidx:
        vb = np.array([E_of((cstar, s_), bi) for s_ in SCALES]); ib = min(max(int(np.argmin(vb)), 1), len(SCALES) - 2); cb = np.polyfit(SCALES[ib - 1:ib + 2], vb[ib - 1:ib + 2], 2)
        sb.append(-cb[1] / (2 * cb[0]) if cb[0] > 0 else np.nan)
    Estart = float(el.mean()); Estart_err = W.boot_chain(gid, lambda s: el[s].mean(), nb=100); Et = E_at(cstar); Etb = np.array([E_at(cstar, bi) for bi in bidx])
    res = dict(tag=tag, n_rows=int(len(words)), alpha0=alpha0, alpha=float(alpha), s_star=float(s_star), s_star_err=float(np.nanstd(sb)), c=float(cstar), E_const=E, EP=EP, table=tab,
               E_var_start=Estart, E_var_start_err=Estart_err, E_var_start_rel_K_FN=(Estart - W.K_FN) / abs(W.K_FN),
               E_var_t=float(Et), E_var_t_err=float(Etb.std()), E_var_t_rel_K_FN=(Et - W.K_FN) / abs(W.K_FN), E_var_t_rel_err=float(Etb.std()) / abs(W.K_FN),
               var_EL=float(el.var()), D_analytic=float(alpha ** 2 * el.var() / (1 + alpha ** 2 * el.var())), ess_t2=W.ess(cur[(cstar, min(SCALES, key=lambda x: abs(x - s_star)))][1]))
    json.dump(res, open(f'{OUT}/choice_{tag}.json', 'w'), indent=1, default=float); log('JOINT DONE ' + json.dumps({k: res[k] for k in ('alpha', 'c', 'E_var_start_rel_K_FN', 'E_var_t_rel_K_FN', 'E_var_t_rel_err', 'D_analytic', 'ess_t2')}))
    return res


class Mix2:
    def __init__(self, words, comp, gid, f1, tp, fphi):
        self.words = np.ascontiguousarray(words, np.uint64); self.comp = comp; self.gid = gid; self.n = len(words); self.p, self.h, self.t = tp; self.fphi = fphi
        self.phi = BE.values(fphi, self.words)
        lu = np.stack([2 * W.logabs(self.p), 2 * W.logabs(self.phi)], 1); self.shift = np.median(lu, 0); self.lz, self.lq = W.mbar(np.where(np.isfinite(lu), lu - self.shift[None], -700), comp, 2)
        self.sc = float(np.median(np.abs(self.t))); self.w = np.exp(-self.lq); self.w = self.w / np.median(self.w); self.tt = self.t / self.sc
        hold = (gid % 20) >= 17; self.held = np.where(hold)[0]; self.train = np.where(~hold)[0]

    def target(self, idx): return self.tt[idx], self.w[idx]


def loop(OUT, DAT, tag, f1, ch, E, EP, c0rows, stages, its, f_init, known):
    alpha, c = ch['alpha'], ch['c']; rng = np.random.default_rng(4321 + abs(hash(tag)) % 1000)
    if known == 'brk': alpha = -alpha
    if known == 'k0': alpha = 0.0
    w0, g0 = c0rows; f = f_init.copy(); cphi = 1.0; wphi = starts(rng, NW); hist = []; ckp = f'{DAT}/loop_{tag}_state.npz'; stage0 = 0
    if os.path.exists(ckp): z = np.load(ckp, allow_pickle=True); f = z['f']; cphi = float(z['c']); stage0 = int(z['stage']); wphi = z['wphi']; hist = list(z['hist']); log(f'resumed after stage {stage0}')
    for r in range(stage0, stages):
        pr, pg, wphi = sample_rows(f, cphi, wphi, BURN0 if r == 0 else BURN, NS, rng)
        words = np.concatenate([w0, pr]); comp = np.concatenate([np.zeros(len(w0), int), np.ones(len(pr), int)]); gid = np.concatenate([g0, pg])
        M = Mix2(words, comp, gid, f1, tvals(f1, words, alpha, E, c, EP), f)
        log(f'stage {r}: rows {M.n} (start {len(w0)}, phi {len(pr)}), logZ {M.lz}, train {len(M.train)} held {len(M.held)}')
        m0 = FIT.metrics(M, M.phi, M.held); log(f'stage {r} start held-out ' + json.dumps(m0))
        ft = ws8lm.fit(BE, M, f, len(M.train), 100 + r, f'{tag}_s{r}', maxit=its, log=log)
        f = ft['fs'][0]; vals = BE.values(f, M.words); mh = FIT.metrics(M, vals, M.held); mt = FIT.metrics(M, vals, M.train)
        log(f'stage {r} END held ' + json.dumps(mh)); log(f'stage {r} END train ' + json.dumps(mt)); cphi = 1.0
        hist.append(dict(stage=r, held=mh, train=mt, start_held=m0, iters=ft['iters'], train_loss=ft['train_loss'], logZ=M.lz.tolist()))
        np.savez(ckp, f=f, c=cphi, stage=r + 1, wphi=wphi, hist=np.array(hist, dtype=object))
    return f, cphi, hist, alpha


def final_eval(f1, f, cphi, alpha, E, c, EP, rng):
    """fresh Born walkers of the start (component 0) and of the final state (component 1): held-out I, D (mixture), ESS, E_own, residuals."""
    w0, g0, _ = sample_rows(f1, 1.0, starts(rng, NW), BURN0, 16, rng); wp, gp, _ = sample_rows(f, cphi, starts(rng, NW), BURN0, 16, rng)
    words = np.concatenate([w0, wp]); comp = np.concatenate([np.zeros(len(w0), int), np.ones(len(wp), int)]); gid = np.concatenate([g0, gp])
    M = Mix2(words, comp, gid, f1, tvals(f1, words, alpha, E, c, EP), f); allr = np.arange(M.n); P, H = BE.hpsi(f, cphi, M.words); res = dict(n_rows=int(M.n), logZ=M.lz.tolist())
    res['I_held_out'] = FIT.metrics(M, M.phi, allr); res['D_mixture'] = FIT.metrics(M, M.p, allr); res['residual'] = FIT.residual_report(M, M.phi, allr)
    i1 = np.where(comp == 1)[0]; el = H[i1] / P[i1]; res['E_own'] = float(el.mean()); res['E_own_err'] = W.boot_chain(gid[i1], lambda s: el[s].mean()); res['E_own_rel_K_FN'] = (res['E_own'] - W.K_FN) / abs(W.K_FN)
    i0 = np.where(comp == 0)[0]; el0 = M.h[i0] / M.p[i0]; res['E_start_fresh'] = float(el0.mean()); res['var_EL_start'] = float(el0.var()); s2 = res['var_EL_start']; res['D_analytic'] = alpha * alpha * s2 / (1 + alpha * alpha * s2)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('OUT'); ap.add_argument('DAT'); ap.add_argument('TAG'); ap.add_argument('START'); ap.add_argument('--E', type=float, required=True); ap.add_argument('--EP', type=float, required=True)
    ap.add_argument('--alpha-from'); ap.add_argument('--known', default=''); ap.add_argument('--stages', type=int, default=3); ap.add_argument('--its', type=int, default=8); ap.add_argument('--alpha0', type=float, default=-0.27196)
    ap.add_argument('--phase', default='all'); a = ap.parse_args(); os.makedirs(a.OUT, exist_ok=True); os.makedirs(a.DAT, exist_ok=True); tag = a.TAG
    z = np.load(a.START); f1 = np.array(z['f'], float); rng = np.random.default_rng(99 + abs(hash(tag)) % 1000)
    base = a.alpha_from
    cp = f'{a.OUT}/choice_{tag}.json'
    if base: ch = json.load(open(base))
    else:
        pw, pg = get_rows(a.DAT, f'rnd_{tag}_pool', f1, 1.0, NPOOLW, NPOOLS, BURN0, rng)
        ch = json.load(open(cp)) if os.path.exists(cp) else joint(a.OUT, a.DAT, tag, f1, a.alpha0, a.E, a.EP, pw, pg)
    if a.phase == 'joint': return
    c0 = get_rows(a.DAT, f'rnd_{tag}_c0', f1, 1.0, NW, NS, BURN0, rng)
    finit = f1.copy()
    if a.known == 'k0':
        g = np.random.default_rng(5).standard_normal(f1.shape); g = 0.5 * (g + g.T); finit = f1 * (1 + 0.03 * g); np.fill_diagonal(finit, 0.0)
    f, cphi, hist, alpha = loop(a.OUT, a.DAT, tag, f1, ch, a.E, a.EP, c0, a.stages, a.its, finit, a.known)
    res = final_eval(f1, f, cphi, alpha, a.E, ch['c'], a.EP, np.random.default_rng(777)); res.update(tag=tag, alpha_used=alpha, c_used=ch['c'], E_used=a.E, EP_used=a.EP, known=a.known, stages=hist, choice=ch)
    if not a.known:
        e = np.load(F.INP + '/eval_K.npz'); lk = e['lnB_K']; sK = np.where(np.cos(lk.imag) >= 0, 1.0, -1.0); wk = e['words'].astype(np.uint64); sub = np.arange(len(wk)) if not os.environ.get('SMOKE') else np.arange(0, len(wk), 100); wk = wk[sub]; sK = sK[sub]
        P = BE.values(f, wk); ov = np.sign(np.sum(np.sign(P) * sK)); dis = (np.sign(P) * ov != sK)
        res['sign_disagreement_K'] = float(dis.mean()); res['sign_disagreement_K_err'] = W.boot_chain(e['chain'][sub], lambda s: dis[s].mean()); res['sign_rows'] = int(len(wk))
    json.dump(res, open(f'{a.OUT}/loop_{tag}.json', 'w'), indent=1, default=float); np.savez(f'{a.OUT}/loop_{tag}.npz', f=f, c=cphi)
    log(f'LOOP DONE {tag}: I held-out {res["I_held_out"]["infidelity"]:.3e}, D mixture {res["D_mixture"]["infidelity"]:.3e}, D analytic {res["D_analytic"]:.3e}, E_own rel K_FN {res["E_own_rel_K_FN"]:.3e}, E_start {res["E_start_fresh"]:.5f}')


if __name__ == '__main__': main()
