"""ws8joint.py OUT [NPOOL]: joint choice of (alpha, c) of the MAIN target t = (1 + alpha (E_L - E)) e^{c f_J} psi_0 by the variational energy of t, reweighted on the existing psi_0 pool
(no new samples).  E[t] = sum_x t(x) (H t)(x)/psi(x)^2 / sum_x (t/psi)^2 over Born rows of psi_0, (H t)(x) = Hd t(x) + sum_b HW_b t(y_b): the one-hop data (psi, H psi, SK, VA, H_xx) of x and of every neighbour
y_b are computed ONCE (two-hop evaluation), then every (alpha, c) is an array operation.  Grid: alpha = s alpha_L, s in 0.3..1.6 (step 0.05), c in {0, 0.2, 0.4, 0.8, 1.3, 2.0}; per c the optimum s by a parabola on the 3 lowest points.
Errors: bootstrap over pool chains (paired differences to (alpha_L, 0)).  Also: Born mean/spread of 1/K(x) (K = SK), ESS of t^2/psi^2.  Known case: c = 0 returns alpha_L."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S
log = W.log


def table(st, codes, quiet=False):
    NB = len(S.BI); n = len(codes); T = {k: np.zeros((n, NB + 1)) for k in ('psi', 'h', 'SK', 'VA', 'hxx')}; M = np.zeros((n, NB + 1), bool)
    q = st.quant(codes)
    for k in T: T[k][:, 0] = q[k]
    M[:, 0] = True; sig = S.unpack(codes)
    for b in range(NB):
        pb, qb = int(S.BI[b]), int(S.BJ[b]); idx = np.nonzero(sig[:, pb] != sig[:, qb])[0]
        if not len(idx): continue
        y = codes[idx] ^ (np.uint64(1) << np.uint64(pb)) ^ (np.uint64(1) << np.uint64(qb)); qy = st.quant(y)
        for k in T: T[k][idx, b + 1] = qy[k]
        M[idx, b + 1] = True
        if b % 32 == 0 and not quiet: log(f'table bond {b}/{NB}')
    return T, M


def energy_curves(st, T, M, scales, cs, EP):
    hw = np.concatenate([[0.0], S.JB / 2]); psi0 = T['psi'][:, 0]; out = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        den = T['hxx'] + T['VA'] - EP; fj = np.log(T['SK']) - np.log(den)
    fin = np.isfinite(fj) & M
    for c in cs:
        add = np.zeros_like(fj) if c == 0 else np.where(fin, c * np.sign(fj) * np.minimum(np.abs(fj), W.F0_CAP), W.NODE)
        ea = np.exp(add)
        for s in scales:
            t = (T['psi'] + st.alpha * s * (T['h'] - st.E * T['psi'])) * ea; t = np.where(M, t, 0.0); r = t[:, 0] / psi0
            ht = T['hxx'][:, 0] * t[:, 0] + (hw[None] * t).sum(1); out[(c, s)] = (r * (ht / psi0), r * r)
    return out


def main():
    OUT = sys.argv[1]; npool = int(sys.argv[2]) if len(sys.argv) > 2 else 131072; st = W.Start(c=0.0); words, chain = W.pool_rows()
    sel = np.arange(0, len(words), max(1, len(words) // npool))[:npool]; codes, ch = words[sel], chain[sel]; t0 = time.time()
    scales = [round(x, 3) for x in np.arange(0.3, 1.601, 0.05)]; cs = [0.0, 0.2, 0.4, 0.8, 1.0, 1.3, 2.0]; res = dict(n=int(len(codes)), alpha_L=st.alpha, E=st.E, EP=W.EP_FN_PSI0, f0=W.F0_CAP)
    if os.environ.get('WS_POOL'):
        import ws8pool as PL, ws8be
        pl = PL.Pool(os.environ['WS_POOL'], log=log); r = pl.map('joint', [(dict(scales=scales, cs=cs), dict(codes=codes[a:b])) for a, b in ws8be.chunks(len(codes), 512)], tag=' joint')
        keys = [(c, s) for c in cs for s in scales]; num = np.concatenate([x['num'] for x in r]); den = np.concatenate([x['den'] for x in r])
        cur = {k: (num[:, i], den[:, i]) for i, k in enumerate(keys)}; T = dict(SK=np.stack([np.concatenate([x['SK'] for x in r])], 1), h=np.stack([np.concatenate([x['h'] for x in r])], 1), psi=np.stack([np.concatenate([x['psi'] for x in r])], 1))
    else:
        T, M = table(st, codes); log(f'table of {len(codes)} rows done {time.time() - t0:.0f}s'); cur = energy_curves(st, T, M, scales, cs, W.EP_FN_PSI0)
    log(f'curves done {time.time() - t0:.0f}s')
    u = np.unique(ch); grp = [np.where(ch == q)[0] for q in u]; rng = np.random.default_rng(3); bidx = [np.concatenate([grp[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(int(os.environ.get('NBOOT', '60')))]
    def E_of(key, idx=None):
        a, b = cur[key]; return a.sum() / b.sum() if idx is None else a[idx].sum() / b[idx].sum()
    ref = (0.0, 1.0); Eref = E_of(ref); Eb_ref = np.array([E_of(ref, bi) for bi in bidx])
    tab = {}
    cur_keys = cur if os.environ.get('FULLGRID') else {k: v for k, v in cur.items() if k[1] in (0.5, 0.75, 1.0)}
    for key in cur_keys:
        e = E_of(key); eb = np.array([E_of(key, bi) for bi in bidx]); tab[f'c={key[0]},s={key[1]}'] = dict(E=e, rel_K_FN=(e - W.K_FN) / abs(W.K_FN), rel_err=float(eb.std() / abs(W.K_FN)),
                                                                        diff_to_lanczos_only=(e - Eref) / abs(W.K_FN), diff_err=float((eb - Eb_ref).std() / abs(W.K_FN)))
    res['grid'] = tab; best = {}
    for c in cs:
        v = np.array([E_of((c, s)) for s in scales]); i = int(np.argmin(v)); i = min(max(i, 1), len(scales) - 2); x = np.array(scales[i - 1:i + 2]); y = v[i - 1:i + 2]
        co = np.polyfit(x, y, 2); so = float(-co[1] / (2 * co[0])) if co[0] > 0 else float(scales[int(np.argmin(v))]); so = min(max(so, scales[0]), scales[-1])
        sb = []
        for bi in bidx:
            vb = np.array([E_of((c, s_), bi) for s_ in scales]); ib = min(max(int(np.argmin(vb)), 1), len(scales) - 2); cb = np.polyfit(scales[ib - 1:ib + 2], vb[ib - 1:ib + 2], 2)
            sb.append(-cb[1] / (2 * cb[0]) if cb[0] > 0 else np.nan)
        best[str(c)] = dict(s_opt_err=float(np.nanstd(sb)), s_opt=so, alpha_opt=so * st.alpha, E_at_grid_min=float(v.min()), rel_K_FN=(float(v.min()) - W.K_FN) / abs(W.K_FN))
    res['best_per_c'] = best
    a, b = cur[(0.0, 1.0)]; r2 = b / b.mean(); res['ess_t2_lanczos'] = W.ess(b); q0 = T['SK'][:, 0]; w = np.ones(len(q0))
    res['invK_mean'] = float((1 / q0).mean()); res['invK_std'] = float((1 / q0).std()); res['invK_min'] = float((1 / q0).min()); res['invK_max'] = float((1 / q0).max()); res['abs_alpha'] = abs(st.alpha)
    res['frac_no_kept_bond'] = float((q0 <= 0).mean()); el = T['h'][:, 0] / T['psi'][:, 0]; res['var_EL'] = float(el.var())
    res['E_lanczos_only'] = Eref; res['E_lanczos_only_rel'] = (Eref - W.K_FN) / abs(W.K_FN)
    json.dump(res, open(f'{OUT}/joint.json', 'w'), indent=1, default=float); log('JOINT DONE ' + json.dumps({k: res[k] for k in ('n', 'best_per_c', 'invK_mean', 'invK_std', 'abs_alpha', 'ess_t2_lanczos', 'E_lanczos_only_rel')}))


if __name__ == '__main__': main()
