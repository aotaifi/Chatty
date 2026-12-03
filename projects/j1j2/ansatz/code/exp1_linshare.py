"""exp1_linshare.py (experiment 1 round-1 gate, ADDITION 1, 12-03): the W-weighted LINEAR SHARE of the pool target c1 = ln|u_S| inside two spans, with held-out R^2.
  R^2 = 1 - sum W (c1 - c1_hat)^2 / sum W (c1 - mean_W c1)^2   (weighted least squares WITH intercept, tiny ridge; held-out = the pool's 'ho' rows: held out BY CONFIGURATION (tail: pool ho flag; bulk: files 36-40), never seen in the fit).
  (a) features of the reach-0 copy net at INITIALISATION: the penultimate activations (exp1_c0_net.C0Net.features; the net's head is zero at init, so its first-order tangent space IS span{features, 1}).  PLACEHOLDER architecture until the 6x6 worker names the real one (--net replaces it).
  (b) the snapshot's own log-derivatives O_k = d Re ln S(x)/d theta_k over all 6176 real parameters (f 64x64, Wre, Wim 64x16, bre, bim 16) [Re O_k: the amplitude tangent; --with_im adds Im O_k as 6176 more columns, informational].
Weights W: the FN-mixed pool weights of s1_weights.fn_weights for the density |S|^2 |u_S| on this pool: fed with c1_eff = c1 + 2 (Re ln S - lnB_0) (= ln(|u| rho), rho = |S|^2/|B_0|^2), betas and decade counts of the S1 pool.
Overfitting guards printed with each share: train R^2, held-out R^2, the SHUFFLED-target held-out R^2 (c1 permuted within decade: must be <= ~0), and p/n.
usage: python exp1_linshare.py TARGETS_DIR OUT.json --alpha A --E E [--params S.npz] [--sets a,b] [--nmax_b 60000] [--net theta.npy] [--selftest]
TARGETS_DIR = exp1_targets.py output (lBreS, EL, words, ho, chain, src, lnB).  alpha, E: alpha_S, E_S (PROVISIONAL M1 values on the CPU prelim: labelled in the output)."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MED = -67.03209121446969; LN10 = np.log(10.0)


def _chunks(n, ch=8192):
    for i in range(0, n, ch): yield slice(i, min(n, i + ch))


def wls_share_idx(X, y, Wt, Wh, tri, hoi, lams=tuple(10.0 ** np.arange(-8, 1.01, 1.0)), val_frac=0.2, seed=0, ch=8192):
    """weighted LS with intercept and a RIDGE CHOSEN ON A VALIDATION SPLIT OF THE TRAIN ROWS (never on the held-out rows): lambda in lams * trace(G)/p; 80/20 split of the train rows, best validation R^2, refit on all train rows.
    X (n, p) any float dtype (not copied: rows are read by chunks), y (n,), Wt/Wh (n,) weights of the train / held-out rows (normalised here), tri/hoi: row index arrays.  Columns standardised with the train weights.
    Returns dict(r2_train, r2_ho, lam, r2_val_best, p, n_train, n_ho).  Memory: one chunk of A (ch x p float64) + the p x p Gram matrices."""
    w = np.zeros(len(y)); w[tri] = Wt[tri] / Wt[tri].sum(); wh = np.zeros(len(y)); wh[hoi] = Wh[hoi] / Wh[hoi].sum()
    mu = np.zeros(X.shape[1]); m2 = np.zeros(X.shape[1])
    for c in _chunks(len(tri), ch): r = tri[c]; Xc = np.asarray(X[r], np.float64); mu += (w[r][:, None] * Xc).sum(0); m2 += (w[r][:, None] * Xc ** 2).sum(0)
    sd = np.sqrt(np.maximum(m2 - mu ** 2, 0.0)); ok = sd > 1e-9 * max(1e-300, sd.max()); sd[~ok] = 1.0
    Ablk = lambda r: np.concatenate([np.ones((len(r), 1)), (np.asarray(X[r], np.float64)[:, ok] - mu[ok]) / sd[ok]], 1)
    def gram(rows, wv):
        G = 0.0; rhs = 0.0
        for c in _chunks(len(rows), ch): r = rows[c]; A = Ablk(r); G = G + A.T @ (wv[r][:, None] * A); rhs = rhs + A.T @ (wv[r] * y[r])
        return G, rhs
    def r2(rows, wv, b):
        ws = wv[rows].sum(); yb = (wv[rows] * y[rows]).sum() / ws; num = 0.0; den = 0.0
        for c in _chunks(len(rows), ch): r = rows[c]; res = y[r] - Ablk(r) @ b; num += (wv[r] * res ** 2).sum(); den += (wv[r] * (y[r] - yb) ** 2).sum()
        return float(1 - num / den)
    rng = np.random.default_rng(seed); vm = rng.random(len(tri)) < val_frac; fit, val = tri[~vm], tri[vm]
    def eig(G, rhs): sc = np.trace(G) / G.shape[0]; ev, U = np.linalg.eigh(G); return ev, U, U.T @ rhs, sc
    beta_of = lambda e, lam: e[1] @ (e[2] / (e[0] + lam * e[3]))
    e = eig(*gram(fit, w)); sc = [r2(val, w, beta_of(e, l)) for l in lams]; lam = lams[int(np.argmax(sc))]; del e
    b = beta_of(eig(*gram(tri, w)), lam)
    return dict(r2_train=r2(tri, w, b), r2_ho=r2(hoi, wh, b), lam=float(lam), r2_val_best=float(max(sc)), p=int(ok.sum()), n_train=int(len(tri)), n_ho=int(len(hoi)))


def wls_share(Xtr, ytr, Wtr, Xho, yho, Who, **kw):
    """array-split wrapper (self-test / small cases): concatenates train and held-out rows and calls wls_share_idx."""
    X = np.concatenate([Xtr, Xho]); y = np.concatenate([ytr, yho]); Wt = np.concatenate([Wtr, np.zeros(len(yho))]); Wh = np.concatenate([np.zeros(len(ytr)), Who])
    return wls_share_idx(X, y, Wt, Wh, np.arange(len(ytr)), np.arange(len(ytr), len(y)), **kw)


def selftest():
    rng = np.random.default_rng(1); n = 6000; p = 200; X = rng.standard_normal((n, p)); beta = rng.standard_normal(p) * 0.2; ho = rng.random(n) < 0.25; W = rng.random(n) + 0.5
    y = X @ beta + 0.3 * rng.standard_normal(n); r = wls_share(X[~ho], y[~ho], W[~ho], X[ho], y[ho], W[ho]); print('known (linear target):', r)
    var_ratio = 0.3 ** 2 / (0.3 ** 2 + (beta ** 2).sum()); assert abs(r['r2_ho'] - (1 - var_ratio)) < 0.03, r
    ys = rng.permutation(y); b = wls_share(X[~ho], ys[~ho], W[~ho], X[ho], ys[ho], W[ho]); print('broken (shuffled target):', b); assert b['r2_ho'] < 0.02, b
    print('SELFTEST OK')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('tdir', nargs='?'); ap.add_argument('out', nargs='?'); ap.add_argument('--alpha', type=float); ap.add_argument('--E', type=float)
    ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_01000.npz'); ap.add_argument('--sets', default='a,b'); ap.add_argument('--nmax_b', type=int, default=60000); ap.add_argument('--net', default=None)
    ap.add_argument('--with_im', action='store_true'); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--seed', type=int, default=3); ap.add_argument('--label', default='')
    a = ap.parse_args()
    if a.selftest: return selftest()
    from s1_weights import fn_weights
    POOLT = os.environ.get('EXP1_POOL_TARGETS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'); meta = json.load(open(f'{POOLT}/meta.json'))
    betas = np.load(meta['pool'])['betas']; m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}
    ld = lambda n: np.load(f'{a.tdir}/{n}.npy'); words, ho, chain, src, lnB, lS, EL = [ld(n) for n in ('words', 'ho', 'chain', 'src', 'lnB', 'lBreS', 'EL')]
    c1 = np.log(np.abs(1.0 + a.alpha * (EL - a.E))); dec = np.floor((2 * lnB - MED) / LN10).astype(int); c1_eff = c1 + 2 * (lS - lnB)
    Wtr, _ = fn_weights(lnB, chain, betas, dec, c1_eff, ~ho, src, m_d); Who, _ = fn_weights(lnB, chain, betas, dec, c1_eff, ho, src, m_d)
    tr, he = ~ho, ho; res = dict(tdir=a.tdir, alpha=a.alpha, E=a.E, label=a.label, n=int(len(c1)), n_ho=int(he.sum()), c1_rms_W=float(np.sqrt((Who[he] * c1[he] ** 2).sum() / Who[he].sum())), sets={})
    import s1_8x8_lib as S1L
    X = S1L.unpack_words(words).astype(np.float64); rng = np.random.default_rng(a.seed)
    shuf = c1.copy()
    for d in np.unique(dec):
        ids = np.nonzero(dec == d)[0]; shuf[ids] = c1[rng.permutation(ids)]
    def run(F, name, rows=None):
        rows = np.arange(len(c1)) if rows is None else rows; r = rows; tri = np.nonzero(tr[r])[0]; hoi = np.nonzero(he[r])[0]       # F row j <-> pool row r[j]
        out = wls_share_idx(F, c1[r], Wtr[r], Who[r], tri, hoi); out['shuffled_r2_ho'] = wls_share_idx(F, shuf[r], Wtr[r], Who[r], tri, hoi)['r2_ho']
        out['p_over_n'] = out['p'] / out['n_train']; res['sets'][name] = out; print(f'{name:28s} lam {out["lam"]:.0e} p {out["p"]:6d} n_train {out["n_train"]:7d} (p/n {out["p_over_n"]:.3f})  R2 train {out["r2_train"]:.4f}  R2 held-out {out["r2_ho"]:.4f}  shuffled-target held-out {out["shuffled_r2_ho"]:+.4f}', flush=True)
    if 'a' in a.sets.split(','):
        import exp1_c0_net as C0M
        net = C0M.C0Net.load(a.net) if a.net else C0M.C0Net(seed=0); res['net_arch'] = C0M.ARCH + ('' if a.net else ' (init seed 0)'); F = net.features(X)
        run(F, 'a_copy_net_features_init')
    if 'b' in a.sets.split(','):
        import jax, jax.numpy as jnp
        jax.config.update('jax_enable_x64', True)
        import pp2_lemma as PL
        z = np.load(a.params); sizes = [z['f'].size, z['Wre'].size, z['Wim'].size, z['bre'].size, z['bim'].size]; th0 = np.concatenate([z[k].ravel() for k in ('f', 'Wre', 'Wim', 'bre', 'bim')]).astype(np.float64); assert th0.size == 6176
        L = int(round(np.sqrt(z['f'].shape[0]))); proj = str(z['proj'])
        def unpack(th):
            o = np.cumsum([0] + sizes); f = th[o[0]:o[1]].reshape(z['f'].shape); Wr = th[o[1]:o[2]].reshape(z['Wre'].shape); Wi = th[o[2]:o[3]].reshape(z['Wim'].shape); br = th[o[3]:o[4]]; bi = th[o[4]:o[5]]
            return PL.PP2(f.astype(jnp.complex128), L=L, proj=proj, rbm='inner', b=br + 1j * bi, W=Wr + 1j * Wi)
        def lnpsi(th, s):
            p = unpack(th); pr = PL._prep_one(p, s, False); return PL._amps(p, pr)[3]
        reg = jax.jit(jax.vmap(jax.grad(lambda th, s: jnp.real(lnpsi(th, s))), in_axes=(None, 0)))
        regi = jax.jit(jax.vmap(jax.grad(lambda th, s: jnp.imag(lnpsi(th, s))), in_axes=(None, 0)))
        chk = np.asarray(jax.jit(jax.vmap(lnpsi, in_axes=(None, 0)))(jnp.asarray(th0), jnp.asarray(X[:64]))); res['b_lnpsi_vs_pool_maxdiff'] = float(np.abs(chk.real - lS[:64]).max()); print('lnpsi(theta) vs stored Re ln S:', res['b_lnpsi_vs_pool_maxdiff'])
        rows = np.arange(len(c1))
        if len(rows) > a.nmax_b:
            keep_h = rng.choice(np.nonzero(he)[0], min(int(he.sum()), a.nmax_b // 4), replace=False); keep_t = rng.choice(np.nonzero(tr)[0], a.nmax_b - len(keep_h), replace=False); rows = np.sort(np.concatenate([keep_h, keep_t]))
            res['b_rows_subsampled'] = int(len(rows))
        t0 = time.time(); O = np.empty((len(rows), 6176 * (2 if a.with_im else 1)), np.float32); CH = 32
        for i in range(0, len(rows), CH):
            blk = X[rows[i:i + CH]]; m = len(blk)
            if m < CH: blk = np.concatenate([blk, np.repeat(blk[:1], CH - m, 0)])
            g = np.asarray(reg(jnp.asarray(th0), jnp.asarray(blk)))[:m]; O[i:i + m, :6176] = g
            if a.with_im: O[i:i + m, 6176:] = np.asarray(regi(jnp.asarray(th0), jnp.asarray(blk)))[:m]
        res['b_sec_O'] = time.time() - t0; print(f'O_k on {len(rows)} rows: {res["b_sec_O"]:.0f}s', flush=True)
        # known case: the exact gradient direction: a target that IS a linear combination of O_k must give R^2 = 1 (held out)
        ytest = np.asarray(O[:, :6176], np.float64) @ np.random.default_rng(2).standard_normal(6176) * 1e-3; tri = np.nonzero(tr[rows])[0]; hoi = np.nonzero(he[rows])[0]
        res['b_known_linear_target_r2_ho'] = wls_share_idx(O[:, :6176], ytest, Wtr[rows], Who[rows], tri, hoi, lams=(1e-12,))['r2_ho']; print('known case (target = O beta): held-out R2', res['b_known_linear_target_r2_ho'])
        run(O, 'b_O_k' + ('_re_im' if a.with_im else '_re'), rows)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
