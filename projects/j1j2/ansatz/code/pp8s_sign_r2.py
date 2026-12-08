#!/usr/bin/env python3
"""pp8s_sign_r2.py OUT --pool NAME:SRC:R1EVAL:WEIGHTS [--pool ...] [--stride S] [--check 50] [--nboot 200]
Second exact round of the pure 8x8 pair product (FN-lead question 2026-12-08): does round 2 repair more sign disagreement with K than round 1's D1 = 4.0e-4?
  psi_1(x) = psi(x) u(x),  u = 1 + a1 (E_L - E1)                (round 1, pp8s_sign.py: a1, E1 from pp_consts.json)
  psi_2(x) = psi_1(x) (1 + a2 (E_L1 - E2)),  E_L1 = (H psi_1)(x) / psi_1(x),  E2 = vmc_pooled.json E1 (VMC energy of psi_1, total).
With r1_a = psi(y_a)/psi(x), r2_ab = psi(z_ab)/psi(x) (pp2_lemma.two_swap_ratios: rank-2/4 minors over the NET flip sets with sign (-1)^e;
z_ab = swap_b(swap_a x), k = 2 disjoint, k = 1 shared site, k = 0 b = a, i.e. back to x), and H = Hd + sum_b (J_b/2) exchange (code convention of pp8s_sign.py):
  q_a = psi_1(y_a)/psi(x) = r1_a (1 + a1 (Hd(y_a) - E1)) + a1 sum_b (J_b/2) r2_ab
  N   = (H psi_1)(x)/psi(x) = Hd(x) u + sum_a (J_a/2) q_a,   E_L1 = N / u,   psi_2/psi = u + a2 (N - E2 u)   (no division; a2 -> -inf: -(N - E2 u)).
a2 -> -inf is the literal limit -(H - E2) psi_1; 'minusH' adds the sign of -H psi_1 (unshifted).
Signs as production: s = sgn Re[w e^{i Im lnB} f] (>= 0 -> +1).  K's sign from the R1EVAL npz (pp8s_sign.py eval_<pool>.npz: lnB_K, and lnB_PP, EL_PP for check (c)).
Per a2: D2 = W(s2 != sK), cure = W(F2 & s1 != sK), spoil = W(F2 & s1 == sK), flip = W(F2), F2 = {s2 != s1}; D2 = D1 - cure + spoil asserted.
One global K sign, fixed by weight majority against round 0 (as pp8s_sign.quantities), redone per bootstrap resample over chains.
Weights: born0 = uniform (the pool's own Born rows), born1 = |u|^2 (psi_1 Born weight on psi Born rows; ESS reported).
Checks: (b) on --check rows: E_L1 and N from the lemma vs direct logB of psi at every y_a and every z = swap_b(y_a) (rel <= 1e-10), plus two broken versions that must
fail: 'nosign' (pp2_lemma _broken=True: the (-1)^(P+Q) part of the minor sign dropped) and 'nonet' (k = 0, 1 endpoints given the naive un-cancelled flip sets
{up_a, up_b} / {dn_a, dn_b} as k = 2).  (c) lnB and E_L from the two-swap call reproduce R1EVAL's lnB_PP and EL_PP (rows used).  PROGRESS lines on stdout."""
import os, sys, json, time, argparse, hashlib, functools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pool', action='append', required=True)
ap.add_argument('--stride', type=int, default=1, help='take every stride-th row of each chain'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--check', type=int, default=50); ap.add_argument('--nboot', type=int, default=200); ap.add_argument('--chunk', type=int, default=128)
ap.add_argument('--pp', default='/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/pp_params_final.npz')
ap.add_argument('--pp_consts', default='/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/pp_consts.json')
ap.add_argument('--vmc_pooled', default='/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sym/rates/consts/vmc_pooled.json')
ap.add_argument('--K_consts', default='/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/K_consts.json')
ap.add_argument('--a2', default='-0.05,-0.1,-0.15,-0.2,-0.25,-0.3,-0.4,-0.5,-0.7,-1.0')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
P = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {m}', flush=True)
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import pp2_lemma as PL
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
pPP = PL.PP2.from_rbmpp_npz(a.pp); lat = pPP.lat
c = json.load(open(a.pp_consts)); a1, E1, wP = float(c['alpha']), float(c['E']), complex(*c['w'])
E2 = float(json.load(open(a.vmc_pooled))['E1']['value']); wK = complex(*json.load(open(a.K_consts))['w'])
BI, BJ, JB = np.asarray(lat.BI), np.asarray(lat.BJ), np.asarray(lat.JB, float); HW = JB / 2
A2 = [0.0] + [float(v) for v in a.a2.split(',')] + [-np.inf]
P(f'start device {jax.devices()[0]} PP {sha(a.pp)[:12]} a1 {a1:.10f} E1 {E1:.10f} E2 {E2:.10f} wP {wP} wK {wK} nI {lat.nI} a2 {A2}')


def unpack(w):
    w = np.asarray(w, np.uint64); return (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)


def Hd(X): return 0.25 * np.sum(JB * X[..., BI] * X[..., BJ], -1)


@functools.partial(jax.jit, static_argnames=('dmax',))
def _two_nonet(p, X, dmax):
    """BROKEN 'nonet': as pp2_lemma._two_j, but every k < 2 endpoint gets the naive flip sets {up_a, up_b(y)}, {dn_a, dn_b(y)} with k = 2 (no net-set cancellation)."""
    A, Am, Bb, bm, ru, rd_, kk, upa, dna = PL._two_moves(p.lat, X, dmax)
    BIj = jnp.asarray(lat.BI); BJj = jnp.asarray(lat.BJ); Bn = X.shape[0]; dB = Bb.shape[2]
    Bs = jnp.where(bm, Bb, 0); bi = BIj[Bs]; bj = BJj[Bs]
    xs = jnp.take_along_axis
    def yv(site):
        xv = xs(X, site.reshape(Bn, -1), 1).reshape(site.shape)
        return jnp.where(site == upa[:, :, None], -1.0, jnp.where(site == dna[:, :, None], 1.0, xv))
    ybi = yv(bi); upb = jnp.where(ybi > 0, bi, bj); dnb = jnp.where(ybi > 0, bj, bi)
    UA = jnp.broadcast_to(upa[:, :, None], Bb.shape); DA = jnp.broadcast_to(dna[:, :, None], Bb.shape)
    naive = bm & (kk < 2)
    ru = jnp.where(naive[..., None], jnp.stack([UA, upb], -1), ru); rd_ = jnp.where(naive[..., None], jnp.stack([DA, dnb], -1), rd_); kk = jnp.where(naive, 2, kk)
    ru1 = jnp.stack([upa, upa], -1)[:, :, None, :]; rd1 = jnp.stack([dna, dna], -1)[:, :, None, :]
    RU = jnp.concatenate([ru1, ru], 2).reshape(Bn, -1, 2); RD = jnp.concatenate([rd1, rd_], 2).reshape(Bn, -1, 2)
    K = jnp.concatenate([Am[:, :, None].astype(jnp.int32), kk], 2).reshape(Bn, -1)
    lB, r = PL._ratios_batch(p, X, RU, RD, K, 1, False)
    r = r.reshape(Bn, dmax, dB + 1)
    return dict(logB=lB, a=jnp.where(Am, A, -1), am=Am, r1=jnp.where(Am, r[:, :, 0], 0.0), b=Bb, bm=bm, r2=jnp.where(bm, r[:, :, 1:], 0.0))


def two(X, variant):
    if variant == 'ok': return PL.two_swap_ratios(pPP, X, 'f64', eval_path='old', walker_chunk=len(X))
    if variant == 'nosign': return PL.two_swap_ratios(pPP, X, 'f64', eval_path='old', walker_chunk=len(X), _broken=True)
    if variant == 'nonet': return _two_nonet(pPP.cast('f64'), jnp.asarray(X), PL._dmax_of(lat, X))
    raise ValueError(variant)


def round2(X, variant='ok'):
    """per row: lnB, E_L, u, N = H psi_1 / psi, E_L1 = N/u"""
    d = {k: np.asarray(v) for k, v in two(X, variant).items()}
    am, A, r1, bm, Bb, r2 = d['am'], d['a'], d['r1'], d['bm'], d['b'], d['r2']
    n, dA = A.shape; hx = Hd(X)
    HWa = np.where(am, HW[np.clip(A, 0, None)], 0.0); HWb = np.where(bm, HW[np.clip(Bb, 0, None)], 0.0)
    EL = hx + np.sum(HWa * r1, 1); u = 1.0 + a1 * (EL - E1)
    Y = np.repeat(X[:, None, :], dA, 1); s = BI[np.clip(A, 0, None)]; t = BJ[np.clip(A, 0, None)]; ii = np.arange(n)[:, None]; jj = np.arange(dA)[None]
    xs_, xt_ = X[ii, s], X[ii, t]; Y[ii, jj, s] = xt_; Y[ii, jj, t] = xs_
    hy = Hd(Y)
    q = r1 * (1.0 + a1 * (hy - E1)) + a1 * np.sum(HWb * r2, 2); q = np.where(am, q, 0.0)
    N = hx * u + np.sum(HWa * q, 1)
    return dict(lnB=d['logB'], EL=EL, u=u, N=N, EL1=N / u, dA=dA)


def direct(X):
    """E_L1 from logB of psi at every y_a and every z = swap_b(y_a) (all bonds b valid in y_a), no lemma"""
    out = dict(EL=[], u=[], N=[], EL1=[]); nz = 0
    for x in X:
        lx = complex(np.asarray(PL.logB(pPP, x[None]))[0]); hx = Hd(x)
        va = np.nonzero(x[BI] != x[BJ])[0]; Ys = []
        for b in va:
            y = x.copy(); y[BI[b]], y[BJ[b]] = x[BJ[b]], x[BI[b]]; Ys.append(y)
        Ys = np.array(Ys); ly = np.asarray(PL.logB(pPP, Ys))
        Zs, own = [], []
        for ia, y in enumerate(Ys):
            for b in np.nonzero(y[BI] != y[BJ])[0]:
                z = y.copy(); z[BI[b]], z[BJ[b]] = y[BJ[b]], y[BI[b]]; Zs.append(z); own.append((ia, b))
        Zs = np.array(Zs); lz = np.asarray(PL.logB(pPP, Zs)); nz += len(Zs)
        ELy = np.array([Hd(y) for y in Ys], complex)
        for (ia, b), l in zip(own, lz): ELy[ia] += HW[b] * np.exp(l - ly[ia])
        EL = hx + np.sum(HW[va] * np.exp(ly - lx)); u = 1 + a1 * (EL - E1)
        q = np.exp(ly - lx) * (1 + a1 * (ELy - E1)); N = hx * u + np.sum(HW[va] * q)
        for k, v in (('EL', EL), ('u', u), ('N', N), ('EL1', N / u)): out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}, nz


def rel(x, y): return float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-300)))


def sgn(l, w, f=1.0): return np.where(np.real(w * np.exp(1j * np.imag(l)) * f) >= 0, 1, -1)


res = dict(files=dict(pp=a.pp, pp_sha=sha(a.pp), pp_consts=a.pp_consts, vmc_pooled=a.vmc_pooled, K_consts=a.K_consts), a1=a1, E1=E1, E2=E2, E2_per_site=E2 / 64,
           wP=[wP.real, wP.imag], wK=[wK.real, wK.imag], a2=[str(v) for v in A2], stride=a.stride, pools={})
for spec in a.pool:
    name, src, r1e, wsel = spec.split(':'); wsel = wsel.split(',')
    z = np.load(src); words = z['words']; chain = z['chain']
    if 'beta' in z.files: m = z['beta'] == 1.0; words, chain = words[m], chain[m]
    e1 = np.load(r1e); assert np.array_equal(e1['words'], words), 'R1EVAL words differ from SRC'
    # subsample: every stride-th row of each chain (by position within the chain)
    o = np.argsort(chain, kind='stable'); cs = chain[o]; rank = np.empty(len(words), np.int64); st = np.searchsorted(cs, cs); rank[o] = np.arange(len(words)) - st
    sel = np.nonzero(rank % a.stride == 0)[0]
    if a.limit: sel = sel[:a.limit]
    w_, ch = words[sel], chain[sel]; lK = e1['lnB_K'][sel]; lP1 = e1['lnB_PP'][sel]; EL1st = e1['EL_PP'][sel]; n = len(sel)
    P(f'pool {name} rows {n} of {len(words)} chains {len(np.unique(ch))} stride {a.stride}')
    info = dict(n_rows_total=int(len(words)), n_rows=int(n), n_chains=int(len(np.unique(ch))), src=src, src_sha=sha(src), r1eval=r1e)
    if a.check:
        Xc = unpack(w_[:a.check]); t = time.time(); dr, nz = direct(Xc); P(f'pool {name} direct check rows {a.check} two-exchange configs {nz} {time.time() - t:.0f}s')
        ck = {}
        for var in ('ok', 'nosign', 'nonet'):
            r = round2(Xc, var)
            ck[var] = dict(rel_EL=rel(r['EL'], dr['EL']), rel_N=rel(r['N'], dr['N']), rel_EL1=rel(r['EL1'], dr['EL1']))
            ck[var]['pass'] = bool(max(ck[var].values()) <= 1e-10); P(f'pool {name} check (b) {var} {ck[var]}')
        ck['n_two_exchange_configs'] = int(nz); ck['n_rows'] = a.check
        ck['verdict'] = 'PASS' if (ck['ok']['pass'] and not ck['nosign']['pass'] and not ck['nonet']['pass']) else 'FAIL'
        info['check_b'] = ck
    lP = np.zeros(n, complex); EL = np.zeros(n, complex); u = np.zeros(n, complex); N = np.zeros(n, complex); t = time.time()
    for i in range(0, n, a.chunk):
        j = min(n, i + a.chunk); r = round2(unpack(w_[i:j]))
        lP[i:j], EL[i:j], u[i:j], N[i:j] = r['lnB'], r['EL'], r['u'], r['N']
        if (i // a.chunk) % 20 == 0 or j == n: P(f'pool {name} eval {j}/{n} elapsed {time.time() - T0:.0f}s rate {(j) / (time.time() - t):.1f} rows/s')
    info['check_c'] = dict(rel_lnB_vs_r1=rel(lP, lP1), max_abs_EL_vs_r1=float(np.max(np.abs(EL - EL1st))), rel_EL_vs_r1=rel(EL, EL1st), max_abs_Im_N=float(np.max(np.abs(N.imag))))
    info['check_c']['pass'] = bool(info['check_c']['rel_lnB_vs_r1'] <= 1e-10 and info['check_c']['rel_EL_vs_r1'] <= 1e-10)
    P(f'pool {name} check (c) {info["check_c"]}')
    EL1 = N / u
    info['mean_EL1_per_site_born1'] = float(np.sum(np.abs(u) ** 2 * EL1.real) / np.sum(np.abs(u) ** 2) / 64)
    np.savez(f'{a.out}/eval_r2_{name}.npz', idx=sel, words=w_, chain=ch, lnB_PP=lP, EL=EL, u=u, N=N)
    sK = sgn(lK, wK); s0 = sgn(lP, wP); s1 = sgn(lP, wP, u)
    S2 = {}
    for v in A2:
        S2[str(v)] = sgn(lP, wP, -(N - E2 * u)) if np.isinf(v) else sgn(lP, wP, u + v * (N - E2 * u))
    S2['minusH'] = sgn(lP, wP, -N)          # sign of -H psi_1 (no shift), for comparison with the a2 -> -inf limit -(H - E2) psi_1
    assert np.array_equal(S2['0.0'], s1)
    uc, inv = np.unique(ch, return_inverse=True); nc = len(uc); oo = np.argsort(inv); st2 = np.searchsorted(inv[oo], np.arange(nc + 1)); gr = [oo[st2[k]:st2[k + 1]] for k in range(nc)]

    def quant(idx, w):
        sKi, s0i, s1i = sK[idx], s0[idx], s1[idx]; wi = w[idx]; W = wi.sum()
        sKf = -sKi if np.sum(wi * s0i * sKi) < 0 else sKi; dis1 = s1i != sKf
        q = dict(D0=float(np.sum(wi * (s0i != sKf)) / W), D1=float(np.sum(wi * dis1) / W))
        for k, s2 in S2.items():
            s2i = s2[idx]; F = s2i != s1i
            q[k] = dict(D2=float(np.sum(wi * (s2i != sKf)) / W), cure=float(np.sum(wi * (F & dis1)) / W), spoil=float(np.sum(wi * (F & ~dis1)) / W), flip=float(np.sum(wi * F) / W))
        return q
    for wname in wsel:
        w = np.ones(n) if wname == 'born0' else np.abs(u) ** 2
        val = quant(np.arange(n), w)
        for k in S2: assert abs(val[k]['D2'] - (val['D1'] - val[k]['cure'] + val[k]['spoil'])) < 1e-12, 'identity D2 = D1 - cure + spoil failed'
        rs = np.random.default_rng(7); bs = [quant(np.concatenate([gr[k] for k in rs.integers(0, nc, nc)]), w) for _ in range(a.nboot)]
        err = dict(D0=float(np.std([b['D0'] for b in bs], ddof=1)), D1=float(np.std([b['D1'] for b in bs], ddof=1)))
        for k in S2: err[k] = {q: float(np.std([b[k][q] for b in bs], ddof=1)) for q in ('D2', 'cure', 'spoil', 'flip')}
        ess = float(w.sum() ** 2 / np.sum(w ** 2))
        info[wname] = dict(value=val, boot_err=err, ess=ess, identity_ok=True)
        P(f'pool {name} weight {wname} ess {ess:.0f} D0 {val["D0"]:.4e}+-{err["D0"]:.1e} D1 {val["D1"]:.4e}+-{err["D1"]:.1e}')
        for k in S2: P(f'pool {name} {wname} a2 {k:>6} ' + ' '.join(f'{q} {val[k][q]:.3e}+-{err[k][q]:.1e}' for q in ('D2', 'cure', 'spoil', 'flip')))
    res['pools'][name] = info
res['wall_s'] = time.time() - T0; json.dump(res, open(f'{a.out}/pp8s_sign_r2.json', 'w'), indent=1)
P(f'PP8S_SIGN_R2 DONE wall {res["wall_s"]:.0f}s -> {a.out}/pp8s_sign_r2.json')
