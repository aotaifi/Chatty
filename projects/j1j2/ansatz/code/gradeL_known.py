"""gradeL_known.py (2026-12-07): known cases of the L-generic grader (gradeL.py / gfmc_bL.py / pp2_lemmaL.py), each with a broken version that must fail.
  case 1  L = 8 regression: gradeL vs grade_hl in one process, same params (rb8_prod), consts (M1), X0, seed: E_mix per block and E_L per walker
          after every block BIT-IDENTICAL (modes K, F, P0; --ratios twoswap --eval_path dedup --audit 2, the production flags).
          broken: gradeL on a params copy with ONE f entry moved by 1e-12 relative must differ (alpha one ulp off did not change 3 blocks of K: too weak).
  case 2  L = 10: E_L[B_0] (complex local energy of B_0 = rbL10_prod params_04150) from the grader (P1Guide mode K amp(): pp2_lemmaL._one_j; and the
          two-swap path _two_pre's x rows) vs the training code's eloc (experiments/rbmpp_6x6/rbmpp_lib.make_fns(...)['eloc'], sha 0ce17b7b = run_metadata
          of rbL10_prod) on 1000 configurations; pass max |dE_L| <= 1e-10 (absolute, E_L ~ -50).  broken: the J2 bonds dropped from the grader's lattice.
  case 3  multi-word key: >= 1e6 distinct N = 100 configurations, key = OR of pp2_lemmaL._bitw over up sites (W = 2 words): no two distinct configs share
          a key.  broken: the one-word key (pp2_lemma._bit, 1 << s) must collide on the same set.  Plus the dedup path end to end at N = 100:
          pp2_lemmaL two_swap_ratios 'dedup' == 'pack' (r1, r2), while pp2_lemma 'dedup' (one-word key) must differ from 'pack'.
  case 4  two-swap vs one-swap guide rows at L = 10 (modes K, F; audit 0 = the raw two-swap rows, and audit 2): rate and d_FN, max relative error <= 1e-7.
          broken: P1Guide broken='bc_swap' must exceed it.
usage: python gradeL_known.py OUTDIR [--cases 1,2,3,4] [--M8 32 --blocks8 3 --n10 1000 --nkey 1000000 --M10 32]   (writes OUTDIR/known.json; prints PASS/FAIL lines)"""
import argparse, hashlib, json, os, shutil, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
P10 = os.environ.get('GK_P10', '/scratch/a/A.Otaifi/rbmppL/prod/rbL10_prod/params_04150.npz')            # env overrides: paths only (Paderborn copies)
RBLIB = os.environ.get('GK_RBLIB', os.path.normpath(os.path.join(HERE, '..', '..', 'experiments', 'rbmpp_6x6')))
X0_8 = os.environ.get('GK_X0_8', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/ts/inputs/X0_E1_0.npy')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
OUT = {}


def say(k, ok, **kw):
    OUT[k] = dict(pass_=bool(ok), **kw); print(f'{"PASS" if ok else "FAIL"} {k} ' + ' '.join(f'{a}={b}' for a, b in kw.items()), flush=True)


def rand_cfg(n, N, seed):
    r = np.random.default_rng(seed); X = np.ones((n, N), np.int8); X[:, N // 2:] = -1
    return r.permuted(X, axis=1)


def neel_cfg(n, L, nswap, seed):
    """Neel state with nswap random anti-aligned nearest-neighbour swaps (low-energy-like configurations)."""
    r = np.random.default_rng(seed); N = L * L; xs, ys = np.arange(N) % L, np.arange(N) // L
    X = np.tile(np.where((xs + ys) % 2 == 0, 1, -1).astype(np.int8), (n, 1))
    for k in range(n):
        for _ in range(nswap):
            i = r.integers(N); j = (i + 1) % L + L * (i // L) if r.random() < 0.5 else (i + L) % N
            X[k, i], X[k, j] = X[k, j], X[k, i]
    return X


def placeholder(a):
    """PLACEHOLDER constants for the 10x10 known cases (B_0's own come from vmc_moments): the identities tested hold for any alpha, E, w."""
    cj = os.path.join(a.out, 'consts_placeholder_L10.json'); json.dump(dict(alpha=-0.17, E=-0.497267 * 100, w=[1.0, 0.0], note='placeholder for known cases only'), open(cj, 'w')); return cj


# ---------------------------------------------------------------------------------------------------- case 1
def case1(a, tmp):
    import grade_hl as H, gradeL as GL
    X0 = np.load(X0_8).astype(np.int8)[:a.M8]
    al, E, w = GL.load_consts(H.G8.M1CONSTS)
    pb = os.path.join(tmp, 'params_broken.npz'); z = dict(np.load(H.G8.PROD8)); f = z['f'].copy(); f[0, 1] *= 1.0 + 1e-12; z['f'] = f; np.savez(pb, **z)   # broken: ONE f entry moved by 1e-12 relative
    kw = dict(ratios='twoswap', eval_path='dedup', tswc=32, audit=2, audit_tol=1e-11, precision='f64')
    for mode in a.modes8.split(','):
        res = {}
        for tag, prm in (('L', None), ('broken', pb)):
            gH, _ = H.build_guide('B0', a.wchunk8, mode=mode, delta=0.1, **kw)
            gL, _ = GL.build_guide(mode, prm, None, H.G8.M1CONSTS, a.wchunk8, delta=0.1, **kw)
            fH = H.GFMCRec(gH, X0.copy(), 0.1, 3101); fL = GL.GFMCRec(gL, X0.copy(), 0.1, 3101)   # own copies: GFMC keeps an int8 contiguous X0 WITHOUT copying and swaps in place
            same_el = [bool(np.array_equal(fH.EL, fL.EL))]; em = []
            for b in range(a.blocks8):
                rH = fH.block(); rL = fL.block(); em.append((rH['emix'], rL['emix']))
                same_el.append(bool(np.array_equal(fH.EL, fL.EL)) and bool(np.array_equal(fH.X, fL.X)))
            ident = all(x == y for x, y in em) and all(same_el); OUT.setdefault('case1_detail', {})[f'{mode}_{tag}'] = dict(el_identical_init_then_blocks=same_el, emix=em)
            dmax = max(abs(x - y) for x, y in em) / 64
            res[tag] = dict(identical=ident, max_dEmix_site=dmax, emix_site=[x / 64 for x, _ in em], el_walkers_identical_per_block=same_el)
        say(f'case1_L8_regression_{mode}', res['L']['identical'] and not res['broken']['identical'], M=a.M8, blocks=a.blocks8,
            identical=res['L']['identical'], max_dEmix_site=res['L']['max_dEmix_site'], E_mix_site=res['L']['emix_site'],
            broken_identical=res['broken']['identical'], broken_max_dEmix_site=res['broken']['max_dEmix_site'])


# ---------------------------------------------------------------------------------------------------- case 2
def case2(a):
    import jax, jax.numpy as jnp, gradeL as GL, pp2_lemmaL as PL
    sys.path.insert(0, RBLIB); import rbmpp_lib as RL; sys.path.remove(RBLIB)
    assert sha(RL.__file__).startswith('0ce17b7b'), sha(RL.__file__)
    z = np.load(P10); p = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
    lat = RL.Lattice(10, 0.5, str(z['proj'])); f64 = RL.make_fns(lat, jnp.float64, bool(z['rbm']))
    ev = jax.jit(jax.vmap(f64['eloc'], in_axes=(None, 0)))
    n = a.n10; XW = os.environ.get('GK_X10')                                     # walker configurations of a P0 chain (Xblocks.npz, last block), if given
    if XW and os.environ.get('GK_X10_ALL'):                                   # all n configurations from the walkers (last saved block of every file in GK_X10, comma list)
        Xw = np.concatenate([np.load(f)['X'][-1] for f in XW.split(',')])[:n]; X = Xw; n = len(X); bounds = [('walkers', 0, n)]
    elif XW:
        Xw = np.load(XW)['X'][-1][:n // 2]; X = np.concatenate([Xw, rand_cfg(n // 4, 100, 7), neel_cfg(n - n // 4 - len(Xw), 10, 30, 8)]); bounds = [('walkers', 0, len(Xw)), ('random', len(Xw), len(Xw) + n // 4), ('neel30', len(Xw) + n // 4, n)]
    else:
        X = np.concatenate([rand_cfg(n // 2, 100, 7), neel_cfg(n - n // 2, 10, 30, 8)]); bounds = [('random', 0, n // 2), ('neel30', n // 2, n)]
    ref = np.concatenate([np.asarray(ev(p, jnp.asarray(X[i:i + 50], jnp.float64))[0]) for i in range(0, n, 50)])
    g, _ = GL.build_guide('K', P10, None, placeholder(a), 50)                              # consts unused by amp(); K = complex E_L of B
    L1, E1 = g.amp(X.astype(np.float64))                                          # one-swap lemma path (_one_j)
    gt, _ = GL.build_guide('K', P10, None, placeholder(a), 50, ratios='twoswap', eval_path='dedup', tswc=16, audit=0)
    s = X.astype(np.float64); anti = X[:, gt.BI] != X[:, gt.BJ]
    Lt, Rt = [], []
    for i in range(0, n, 50):                                                    # x rows of the two-swap path: ln B and r1 from ONE two-swap pass
        si = s[i:i + 50]; an = anti[i:i + 50]; wi, bi = np.nonzero(an); Y = si[wi].copy(); q = np.arange(len(wi)); Y[q, gt.BI[bi]] = si[wi, gt.BJ[bi]]; Y[q, gt.BJ[bi]] = si[wi, gt.BI[bi]]
        l_, R_ = gt._two_pre(si, an, wi, bi, Y); Lt.append(l_[:len(si)]); Rt.append(R_[:len(si)])
    Lt = np.concatenate(Lt); Rt = np.concatenate(Rt)
    E2 = 0.25 * np.sum(gt.JB * s[:, gt.BI] * s[:, gt.BJ], 1) + np.sum(PL.lattice(10, g.p.proj).HW * Rt, 1)
    d1 = float(np.max(np.abs(E1 - ref))); d2 = float(np.max(np.abs(E2 - ref)))
    rel = lambda E_: np.abs(E_ - ref) / np.maximum(np.abs(ref), 1.0)                  # relative to |E_L| (E_L of random configurations reaches |E_L| ~ 1e3)
    r1, r2 = float(np.max(rel(E1))), float(np.max(rel(E2))); sub = {}
    for nm, i0, i1 in bounds:
        sub[nm] = dict(n=i1 - i0, max_absEL=float(np.max(np.abs(ref[i0:i1]))), oneswap_max_abs=float(np.max(np.abs(E1 - ref)[i0:i1])), oneswap_max_rel=float(np.max(rel(E1)[i0:i1])),
                       twoswap_max_abs=float(np.max(np.abs(E2 - ref)[i0:i1])), twoswap_max_rel=float(np.max(rel(E2)[i0:i1])))
    # broken: J2 bonds dropped from the grader's lattice (JB, HW of the J2 bonds -> 0 while the broken guide is built)
    lt = PL.lattice(10, g.p.proj); JB0, HW0 = lt.JB.copy(), lt.HW.copy(); nn = lt.NB // 2
    try:
        lt.JB = JB0.copy(); lt.JB[nn:] = 0; lt.HW = HW0.copy(); lt.HW[nn:] = 0
        gb, _ = GL.build_guide('K', P10, None, placeholder(a), 50); _, Eb = gb.amp(X.astype(np.float64))
    finally:
        lt.JB, lt.HW = JB0, HW0
    db = float(np.max(np.abs(Eb - ref)))
    say('case2_L10_EL', r1 <= 1e-10 and r2 <= 1e-10 and float(np.max(rel(Eb))) > 1e-10, n=n, criterion='max |dE_L|/max(|E_L|,1) <= 1e-10', max_rel_oneswap=r1, max_rel_twoswap=r2,
        max_abs_dEL_oneswap=d1, max_abs_dEL_twoswap=d2, subsets=sub, broken_noJ2_max_rel=float(np.max(rel(Eb))), broken_noJ2_max_abs_dEL=db)


# ---------------------------------------------------------------------------------------------------- case 3
def case3(a):
    import jax, jax.numpy as jnp, pp2_lemmaL as PL, pp2_lemma as P8
    N = 100; n = a.nkey; W = PL.nwords(N)
    # the set: n/2 random Sz = 0 configurations + n/4 partners with two opposite spins on sites >= 64 swapped (one-word key with 1 << s = 0 for s >= 64: same key)
    #          + n/4 partners with sites s, s + 64 (opposite spins) swapped (one-word key with the shift taken mod 64: same key)
    r = np.random.default_rng(11); X = rand_cfg(n // 2, N, 11); P = [X]
    for kind in ('hi', 'wrap'):
        Y = X[:n // 4].copy()
        for k in range(len(Y)):
            if kind == 'hi':
                hi = np.arange(64, N); u = hi[Y[k, hi] > 0]; d = hi[Y[k, hi] < 0]; i, j = r.choice(u), r.choice(d)
            else:
                c = np.nonzero(Y[k, :N - 64] != Y[k, 64:])[0]; i = r.choice(c); j = i + 64
            Y[k, i], Y[k, j] = Y[k, j], Y[k, i]
        P.append(Y)
    X = np.concatenate(P); Xu = np.unique(X, axis=0); nd = len(Xu)
    up = np.argsort(-Xu, axis=1, kind='stable')[:, :N // 2].astype(np.int32)      # the 50 up sites of every config
    kn, ko = [], []
    for i in range(0, nd, 50000):
        u = jnp.asarray(up[i:i + 50000])
        kn.append(np.asarray(jax.lax.reduce(PL._bitw(u, W), np.uint64(0), jax.lax.bitwise_or, (1,))))
        ko.append(np.asarray(jax.lax.reduce(P8._bit(u), np.uint64(0), jax.lax.bitwise_or, (1,))))
    kn = np.concatenate(kn); ko = np.concatenate(ko)
    un = len(np.unique(kn, axis=0)); uo = len(np.unique(ko))
    kc = np.concatenate([P8._cfg_keys(Xu[i:i + 50000]) for i in range(0, nd, 50000)]); uc = len(np.unique(kc))   # pp2_lemma's numpy configuration key (CNN dedup)
    sh = int(np.asarray(jnp.left_shift(jnp.uint64(1), jnp.uint64(70))))
    say('case3_multiword_key', nd >= 1_000_000 and un == nd and uo < nd and uc < nd, distinct_configs=nd, W=W, distinct_keys_multiword=un, distinct_keys_oneword_jnp_broken=uo,
        oneword_jnp_collisions=nd - uo, oneword_numpy_cfgkey_collisions=nd - uc, jnp_1_shl_70=sh)
    # end to end: dedup vs pack at N = 100
    Xw = np.concatenate([rand_cfg(a.M10 // 2, N, 12), neel_cfg(a.M10 - a.M10 // 2, 10, 30, 13)]).astype(np.float64)
    pL = PL.PP2.from_rbmpp_npz(P10); p8 = P8.PP2.from_rbmpp_npz(P10)
    def cmp(mod, p):
        dd = mod.two_swap_ratios(p, Xw, 'f64', walker_chunk=16, eval_path='dedup'); dp = mod.two_swap_ratios(p, Xw, 'f64', walker_chunk=16, eval_path='pack')
        r = lambda d: np.concatenate([np.asarray(d['r1']).ravel(), np.asarray(d['r2']).ravel()])
        a_, b_ = r(dd), r(dp); return float(np.max(np.abs(a_ - b_)) / np.max(np.abs(b_))), int(np.sum(~np.isclose(a_, b_, rtol=1e-8, atol=0)))
    eL, nL = cmp(PL, pL); e8, n8 = cmp(P8, p8)
    say('case3_dedup_vs_pack_N100', eL <= 1e-10 and e8 > 1e-6, walkers=len(Xw), pp2_lemmaL_maxrel=eL, pp2_lemmaL_nbad=nL, old_pp2_lemma_maxrel_broken=e8, old_nbad_broken=n8)


# ---------------------------------------------------------------------------------------------------- case 4
def case4(a):
    import gradeL as GL
    cj = placeholder(a)
    X = np.concatenate([rand_cfg(a.M10 // 2, 100, 21), neel_cfg(a.M10 - a.M10 // 2, 10, 30, 22)])
    for mode in ('K', 'F'):
        g1, _ = GL.build_guide(mode, P10, None, cj, 64)
        R1, D1 = g1.rows(X)
        out = {}
        for tag, kw in (('audit0', dict(audit=0)), ('audit2', dict(audit=2)), ('broken_bc_swap', dict(audit=0, broken='bc_swap'))):
            g2, _ = GL.build_guide(mode, P10, None, cj, 64, ratios='twoswap', eval_path='dedup', tswc=16, **kw)
            R2, D2 = g2.rows(X)
            er = float(np.max(np.abs(R2 - R1)) / np.max(np.abs(R1))); ed = float(np.max(np.abs(D2 - D1) / np.abs(D1)))
            out[tag] = max(er, ed)
        say(f'case4_twoswap_vs_oneswap_L10_{mode}', out['audit0'] <= 1e-7 and out['audit2'] <= 1e-7 and out['broken_bc_swap'] > 1e-7, walkers=len(X),
            maxrel_audit0=out['audit0'], maxrel_audit2=out['audit2'], broken_bc_swap_maxrel=out['broken_bc_swap'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--cases', default='1,2,3,4')
    ap.add_argument('--M8', type=int, default=32); ap.add_argument('--blocks8', type=int, default=3); ap.add_argument('--wchunk8', type=int, default=256); ap.add_argument('--modes8', default='K,F,P0')
    ap.add_argument('--n10', type=int, default=1000); ap.add_argument('--nkey', type=int, default=1_000_000); ap.add_argument('--M10', type=int, default=32)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import jax; OUT['device'] = str(jax.devices()[0]); OUT['code_sha256'] = {f: sha(os.path.join(HERE, f)) for f in ('gradeL.py', 'gfmc_bL.py', 'pp2_lemmaL.py', 'gradeL_known.py', 'grade_hl.py', 'gfmc_b2.py', 'pp2_lemma.py')}
    import tempfile
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        for c in a.cases.split(','):
            tc = time.time()
            {'1': lambda: case1(a, tmp), '2': lambda: case2(a), '3': lambda: case3(a), '4': lambda: case4(a)}[c]()
            print(f'case {c} {time.time() - tc:.0f}s', flush=True)
    OUT['sec'] = time.time() - t0; OUT['all_pass'] = all(v['pass_'] for k, v in OUT.items() if isinstance(v, dict) and 'pass_' in v)
    json.dump(OUT, open(os.path.join(a.out, 'known.json'), 'w'), indent=1, default=float)
    print(f'GRADEL_KNOWN {"ALL PASS" if OUT["all_pass"] else "FAIL"} {os.path.join(a.out, "known.json")}', flush=True)


if __name__ == '__main__':
    main()
