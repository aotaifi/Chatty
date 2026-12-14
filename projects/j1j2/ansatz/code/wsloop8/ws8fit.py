"""ws8fit.py: WHOLE-STATE LOOP 8x8 round 1 driver.  usage:
  ws8fit.py pool  OUT DAT               known (ii) + D_1: two-hop variational energy of the exact t_1 on the psi_0 pool, psi_0's own E and variance, D_1 analytic
  ws8fit.py loop  OUT DAT TAG [--alpha-scale X] [--stages N] [--its K]   the mixture-law refit (TAG: r1 | k0 (alpha = 0 known case) | brk (alpha flipped, broken version)) -> OUT/loop_<TAG>.json/.npz
env: NCH0 (pool chains used for the psi_0 component, default 512), NW (walkers per sampled component, 1024), NS (rows per walker, 32), BURN0/BURN (sweeps), SMOKE.
Rows/weights/loss/optimiser: see ws8lib.py docstring and ppsum8/fit8.py (LM with Marquardt floor).  Held out: 15% of every refresh (by chain / walker) inside each stage,
and a FINAL fully fresh set (pool chains >= NCH0, fresh |t|^2 walkers, fresh walkers of the final state) for the quoted held-out numbers."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W
import ppsum8lib as S
import fit8 as F
import ws8be, ws8lm
BE = ws8be.backend()

NCH0 = int(os.environ.get('NCH0', '512')); NW = int(os.environ.get('NW', '1024')); NS = int(os.environ.get('NS', '32')); THIN = 4
BURN0 = int(os.environ.get('BURN0', '100')); BURN = int(os.environ.get('BURN', '40')); NC = int(os.environ.get('NUMBA_NUM_THREADS', '1'))
log = W.log


def core_h(): return (time.time() - W.T0) * NC / 3600.0


class Mix:
    """rows of the three components + values; D-interface of fit8.fit (train, words, target)."""
    def __init__(self, words, comp, gid, st, fstate):
        self.words = np.ascontiguousarray(words, np.uint64); self.comp = comp; self.gid = gid; self.st = st; self.n = len(words)
        self.p, self.h, self.t = st.tvals(self.words)
        self.fphi, self.cphi = fstate
        self.phi = BE.values(self.fphi, self.words) * self.cphi
        lu = np.stack([2 * W.logabs(self.p), 2 * W.logabs(self.phi), 2 * W.logabs(self.t)], 1)
        self.shift = np.median(lu[np.isfinite(lu[:, 0])], 0); self.lz, self.lq = W.mbar(np.where(np.isfinite(lu), lu - self.shift[None], -700), comp, 3)
        self.sc = float(np.median(np.abs(self.t))); self.w = np.exp(-self.lq); self.w = self.w / np.median(self.w)   # w_i ~ 1/q_i, scaled to median 1 (tiny absolute scales stall the LM solve: dbg 12-14)
        self.tt = self.t / self.sc
        hold = (gid % 20) >= 17                                # 15% of walkers / chains of every component
        self.held = np.where(hold)[0]; self.train = np.where(~hold)[0]

    def target(self, idx): return self.tt[idx], self.w[idx]


def infid(w, t, a, idx=None):
    if idx is not None: w, t, a = w[idx], t[idx], a[idx]
    x = np.sum(w * t * a); b = np.sum(w * t * t); c = np.sum(w * a * a); return float(1 - x * x / (b * c))


def metrics(M, vals, idx, other=None):
    """infidelity of vals (phi values on M rows, any scale) against t on rows idx, its bootstrap error by group, the ESS of the weights."""
    w, t = M.w, M.tt; I = infid(w, t, vals, idx)
    gid = M.gid[idx] + 100000 * M.comp[idx]
    wi, ti, vi = w[idx], t[idx], vals[idx]
    err = W.boot_chain(gid, lambda s: infid(wi[s], ti[s], vi[s]), nb=100)
    q = np.exp(M.lq)[idx]
    m = dict(n=int(len(idx)), infidelity=I, infidelity_err=err, ess_w=W.ess(w[idx]), ess_phi2_over_q=W.ess(vals[idx] ** 2 * w[idx]), ess_t2_over_q=W.ess(t[idx] ** 2 * w[idx]),
             frac_ess_min=min(W.ess(vals[idx] ** 2 * w[idx]), W.ess(t[idx] ** 2 * w[idx])) / len(idx))
    return m


def residual_report(M, vals, idx):
    """where Sum w e^2 sits: e = c phi - t (c by weighted LS on idx)."""
    w, t = M.w[idx], M.tt[idx]; v = vals[idx]; c = np.sum(w * t * v) / np.sum(w * v * v); e = w * (c * v - t) ** 2; tot = e.sum(); r = {}
    for nm, key in (('psi0', np.abs(M.p[idx])), ('phi', np.abs(v))):
        o = np.argsort(key)
        for fr in (0.01, 0.001): r[f'share_smallest_{nm}_{fr}'] = float(e[o[:max(1, int(fr * len(o)))]].sum() / tot)
    so = np.sort(e)[::-1]
    for k in (5, 20, 100): r[f'share_top{k}'] = float(so[:k].sum() / tot)
    return r


def start_walkers(rng, words0, chain0, n):
    sel = rng.choice(np.where(chain0 >= NCH0)[0], n, replace=False); return words0[sel]


def sample_component(kind, st, fstate, start, nburn, rng, seed):
    """returns rows (NS x nw), group ids, final walkers."""
    cur = np.array(start, np.uint64); nw = len(cur); rows = []; gid = []
    def adv(n):
        nonlocal cur
        if kind == 'phi':
            cur, acc, dr = BE.walk(fstate[0], fstate[1], cur, n, rng); return acc, dr
        cur, acc = BE.tsamp(st, cur, n, rng); return acc, 0.0
    acc, dr = adv(nburn); log(f'sample {kind}: burn {nburn} sweeps acc {acc:.3f} drift {dr:.1e} (core-h {core_h():.1f})')
    for s in range(NS):
        acc, dr = adv(THIN); rows.append(cur.copy()); gid.append(np.arange(nw))
    return np.concatenate(rows), np.concatenate(gid), cur


def loop(OUT, DAT, tag, alpha_scale=1.0, stages=4, its=10, c=0.0):
    st = W.Start(alpha=W.consts()[0] * alpha_scale, c=c); words0, chain0 = W.pool_rows(); rng = np.random.default_rng(1234 + {'r1': 0, 'ctrl': 0, 'main': 11}.get(tag, 7))
    f = st.f.copy(); c = 1.0
    sel0 = np.where(chain0 < NCH0)[0]; w0, g0 = words0[sel0], chain0[sel0]
    wphi = start_walkers(rng, words0, chain0, NW); wt = start_walkers(rng, words0, chain0, NW)
    # |t|^2 rows are independent of phi: sampled once per run (re-used at every stage), plus fresh ones for the final set
    tck = f'{DAT}/loop_{tag}_trows.npz'
    if os.path.exists(tck): z = np.load(tck); tr, tg = z['rows'], z['gid']
    else:
        tr, tg, _ = sample_component('t', st, None, wt, BURN0, rng, 1); np.savez(tck, rows=tr, gid=tg)
    # LS scale of the start state
    hist = []; ck = f'{DAT}/loop_{tag}_state.npz'; stage0 = 0
    if os.path.exists(ck): z = np.load(ck, allow_pickle=True); f = z['f']; c = float(z['c']); stage0 = int(z['stage']); wphi = z['wphi']; hist = list(z['hist']); log(f'resumed after stage {stage0}')
    for r in range(stage0, stages):
        pr, pg, wphi = sample_component('phi', st, (f, c), wphi, BURN0 if r == 0 else BURN, rng, r)
        words = np.concatenate([w0, pr, tr]); comp = np.concatenate([np.zeros(len(w0), int), np.ones(len(pr), int), 2 * np.ones(len(tr), int)])
        gid = np.concatenate([g0, pg, tg]); M = Mix(words, comp, gid, st, (f, c))
        log(f'stage {r}: rows {M.n} (p0 {len(w0)}, phi {len(pr)}, t {len(tr)}), logZ {M.lz}, train {len(M.train)} held {len(M.held)}')
        m0 = metrics(M, M.phi, M.held); log(f'stage {r} start held-out ' + json.dumps({k: v for k, v in m0.items()}))
        ft = ws8lm.fit(BE, M, f, len(M.train), 100 + r, f'{tag}_s{r}', maxit=its, log=log)
        f = ft['fs'][0]; cc = float(ft['c'][0]); vals = BE.values(f, M.words)
        mh = metrics(M, vals, M.held); mt = metrics(M, vals, M.train)
        log(f'stage {r} END held ' + json.dumps(mh)); log(f'stage {r} END train ' + json.dumps(mt))
        c = 1.0                                                       # the gauge: |Phi|_w = 1 inside fit; the state is Phi(f) up to scale (infidelity is scale free)
        hist.append(dict(stage=r, held=mh, train=mt, start_held=m0, iters=ft['iters'], train_loss=ft['train_loss'], logZ=M.lz.tolist(), core_h=core_h()))
        np.savez(ck, f=f, c=c, stage=r + 1, wphi=wphi, hist=np.array(hist, dtype=object))
    return f, c, hist, st, (w0, g0, tr, tg)


def final_eval(OUT, DAT, tag, f, c, st, words0, chain0, rng):
    """fresh held-out set: pool chains NCH0.. (psi_0 rows never trained on), fresh |t|^2 walkers, fresh walkers of the final state.  Also D_1 (psi_0 vs t on the same rows),
    energy of the final state from its own rows (mean E_L over its Born rows)."""
    sel = np.where((chain0 >= NCH0) & (chain0 < 2 * NCH0))[0]; w0, g0 = words0[sel], chain0[sel]
    wt = start_walkers(rng, words0, chain0, NW); tr, tg, _ = sample_component('t', st, None, wt, BURN0, rng, 99)
    wp = start_walkers(rng, words0, chain0, NW); pr, pg, _ = sample_component('phi', st, (f, c), wp, BURN0, rng, 98)
    words = np.concatenate([w0, pr, tr]); comp = np.concatenate([np.zeros(len(w0), int), np.ones(len(pr), int), 2 * np.ones(len(tr), int)]); gid = np.concatenate([g0 % 20 * 0 + g0, pg, tg])
    gid = gid % 1000000
    M = Mix.__new__(Mix); 
    M.words = np.ascontiguousarray(words); M.comp = comp; M.gid = gid; M.st = st; M.n = len(words); M.p, M.h, M.t = st.tvals(M.words); M.fphi, M.cphi = f, c   # st.tvals: local numba (single image, cheap)
    P, H = BE.hpsi(f, c, M.words); M.phi = P
    lu = np.stack([2 * W.logabs(M.p), 2 * W.logabs(M.phi), 2 * W.logabs(M.t)], 1); M.shift = np.median(lu, 0); M.lz, M.lq = W.mbar(lu - M.shift[None], comp, 3)
    M.sc = float(np.median(np.abs(M.t))); M.w = np.exp(-M.lq); M.w = M.w / np.median(M.w); M.tt = M.t / M.sc
    allr = np.arange(M.n); res = dict(n_rows=int(M.n), logZ=M.lz.tolist())
    res['I_1_held_out'] = metrics(M, M.phi, allr)
    res['D_1_mixture'] = metrics(M, M.p, allr)
    res['residual'] = residual_report(M, M.phi, allr)
    # energy of the final state: own rows (component 1): mean E_L, bootstrap by walker; and mixture reweighting E = sum w phi H phi / sum w phi^2
    i1 = np.where(comp == 1)[0]; el = H[i1] / P[i1]; g1 = gid[i1]
    res['E_own'] = float(el.mean()); res['E_own_err'] = W.boot_chain(g1, lambda s: el[s].mean()); res['E_own_rel_K_FN'] = (res['E_own'] - W.K_FN) / abs(W.K_FN)
    Er = float(np.sum(M.w * P * H) / np.sum(M.w * P * P)); res['E_reweight_mix'] = Er
    # psi_0 and exact t_1: energies / variance from the psi_0 rows of this set
    i0 = np.where(comp == 0)[0]; el0 = M.h[i0] / M.p[i0]
    res['E_psi0_fresh'] = float(el0.mean()); res['var_EL_psi0'] = float(el0.var()); res['var_EL_psi0_err'] = W.boot_chain(g0, lambda s: el0[s].var())
    a = st.alpha; s2 = res['var_EL_psi0']; res['D_1_analytic'] = a * a * s2 / (1 + a * a * s2)
    return res, M, H


def main():
    cmd = sys.argv[1]; OUT, DAT = sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True); os.makedirs(DAT, exist_ok=True)
    if cmd == 'pool': return pool(OUT, DAT)
    tag = sys.argv[4]; sc = 1.0; stages = 4; its = 10
    if '--alpha-scale' in sys.argv: sc = float(sys.argv[sys.argv.index('--alpha-scale') + 1])
    if tag == 'k0': sc = 0.0
    if tag == 'brk': sc = -1.0
    if '--stages' in sys.argv: stages = int(sys.argv[sys.argv.index('--stages') + 1])
    if '--its' in sys.argv: its = int(sys.argv[sys.argv.index('--its') + 1])
    cc = float(sys.argv[sys.argv.index('--c') + 1]) if '--c' in sys.argv else 0.0
    f, c, hist, st, _ = loop(OUT, DAT, tag, sc, stages, its, cc)
    words0, chain0 = W.pool_rows(); rng = np.random.default_rng(777)
    res, M, H = final_eval(OUT, DAT, tag, f, c, st, words0, chain0, rng)
    res.update(tag=tag, alpha_used=st.alpha, c_used=st.c, EP_used=st.EP, E_used=st.E, stages=hist, core_h=core_h())
    # K's Born rows: sign disagreement of the stored state with K (global sign by overlap), by K's Born weight
    if tag in ('r1', 'ctrl', 'main') or os.environ.get('SIGNK'):
        e = np.load(F.INP + '/eval_K.npz'); lk = e['lnB_K']; sK = np.where(np.cos(lk.imag) >= 0, 1.0, -1.0); lam = lk.real; wk = e['words'].astype(np.uint64)
        sub = np.arange(len(wk)) if not os.environ.get('SMOKE') else np.arange(0, len(wk), 50)
        P = BE.values(f, wk[sub]); ov = np.sign(np.sum(np.sign(P) * sK[sub])); dis = (np.sign(P) * ov != sK[sub])
        res['sign_disagreement_K'] = float(dis.mean()); res['sign_disagreement_K_err'] = W.boot_chain(e['chain'][sub], lambda s: dis[s].mean()); res['sign_rows'] = int(len(sub))
        # K-weighted: ratio ln|phi|-ln|K|; also infidelity to K on its rows (context)
    res['core_h_total'] = core_h()
    json.dump(res, open(f'{OUT}/loop_{tag}.json', 'w'), indent=1, default=float)
    np.savez(f'{OUT}/loop_{tag}.npz', f=f, c=c)
    log(f'LOOP DONE {tag}: I_1 held-out {res["I_1_held_out"]["infidelity"]:.3e}, D_1 mixture {res["D_1_mixture"]["infidelity"]:.3e}, D_1 analytic {res["D_1_analytic"]:.3e}, E_own rel K_FN {res["E_own_rel_K_FN"]:.3e}')


def pool(OUT, DAT):
    st = W.Start(); words0, chain0 = W.pool_rows(); n = int(os.environ.get('NPOOL', len(words0))); sel = np.arange(0, len(words0), len(words0) // n)[:n] if n < len(words0) else np.arange(len(words0))
    w, ch = words0[sel], chain0[sel]; t0 = time.time()
    if os.environ.get('WS_POOL'):
        import ws8pool as PL
        pl = PL.Pool(os.environ['WS_POOL'], log=log); r = pl.map('ht2', [(dict(alpha=st.alpha, c=0.0, EP=st.EP), dict(codes=w[a:b])) for a, b in ws8be.chunks(len(w), 512)], tag=' ht2')
        p, h, ht = (np.concatenate([x[k] for x in r]) for k in ('p', 'h', 'ht'))
    else: p, h, ht = st.ht_two_hop(w)
    log(f'two-hop on {len(w)} rows {time.time() - t0:.0f}s')
    t = p + st.alpha * (h - st.E * p); r = t / p; hr = ht / p
    E1 = float(np.sum(r * hr) / np.sum(r * r)); E1err = W.boot_chain(ch, lambda s: np.sum(r[s] * hr[s]) / np.sum(r[s] * r[s]))
    el = h / p; E0 = float(el.mean()); E0err = W.boot_chain(ch, lambda s: el[s].mean()); s2 = float(el.var()); s2e = W.boot_chain(ch, lambda s: el[s].var())
    a = st.alpha; res = dict(n=int(len(w)), E_t1=E1, E_t1_err=E1err, E_t1_rel_K_FN=(E1 - W.K_FN) / abs(W.K_FN), E_t1_rel_err=E1err / abs(W.K_FN),
                             E_psi0=E0, E_psi0_err=E0err, E_psi0_rel_K_FN=(E0 - W.K_FN) / abs(W.K_FN), var_EL_psi0=s2, var_err=s2e, alpha=a, E_const=st.E,
                             D_1_analytic=a * a * s2 / (1 + a * a * s2), ess_t2=W.ess(r * r), sec=time.time() - t0, rel_to_E_K_var=(E1 - W.E_K_VAR) / abs(W.E_K_VAR))
    # D_1 from the rows directly (psi_0 vs t under the psi_0 Born weights): 1 - (sum r)^2/(n sum r^2)
    res['D_1_direct_born'] = float(1 - r.sum() ** 2 / (len(r) * np.sum(r * r)))
    json.dump(res, open(f'{OUT}/pool_known.json', 'w'), indent=1, default=float); log('POOL DONE ' + json.dumps(res))


if __name__ == '__main__':
    main()
