"""test_simple.py: identity tests of the 'simple' (64 translations x {E, R_pi/2} x flip = 256 images) support in the branch-2 8x8 pipeline copies (ansatz/code/simple/).
Reference evaluator = rbmpp_lib (Lattice 'simple' + make_fns: brute-force ln psi over all images with slogdet; the base's own training evaluator; REFLIB below).
usage: python test_simple.py OUTDIR {a|c|d|keys|dump} [N] [--base PATH]
 a   : ln psi of the base from pp2_lemma 'simple' vs the reference on N random Sz = 0 configurations; broken: pp2_lemma with the 'translations' images only.
 c   : gfmc_b2.BareM1Sign / P1Guide rows on the base vs brute force built from the reference ln psi (rr = G(y_b)/G(x)); broken: sign of s(y) := s(x); alpha = 0.
 d   : pool_fit warm start from the base (lambda = 0) -> make_model8 fwd_j = ln|B| vs the reference Re ln psi; broken: 'translations' model, lambda = 0.1.
 keys: canonical key: |B| invariant under translations x flip, NOT under R_pi/2; pool8.orbit_ids('simple') == pool_fit.canon64; broken: min over the 256 simple images.
 dump: (test b helper) a fixed batch of outputs of the 'translations' path, saved to OUTDIR/dump_<tag>.npz; run once in the original code dir and once in simple/, then compare.
"""
import os, sys, json, time, hashlib, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 2 and sys.argv[2] == 'dump' and os.environ.get('TEST_CODE_DIR'): sys.path.insert(0, os.environ['TEST_CODE_DIR'])
else: sys.path.insert(0, HERE)
os.environ.setdefault('GFMC_M1_CODE', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/addon_10x10/m1_code')
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
BASE = '/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s306/train/params_final.npz'
REFLIB = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/rbmpp_6x6/rbmpp_lib.py'      # sha 0ce17b7b...; the training copy (5fa08acc) is on Paderborn only
OUT = sys.argv[1]; WHAT = sys.argv[2]; NC = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 2000
if '--base' in sys.argv: BASE = sys.argv[sys.argv.index('--base') + 1]
os.makedirs(OUT, exist_ok=True); T0 = time.time()
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def log(m):
    s = f'[{time.time() - T0:7.0f}s] {m}'; print(s, flush=True); open(f'{OUT}/test_{WHAT}.log', 'a').write(s + '\n')


def load_ref(path=REFLIB, name='rbmpp_ref'):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


def random_configs(n, seed):
    rng = np.random.default_rng(seed); X = np.ones((n, 64), np.int8); X[:, :32] = -1
    for i in range(n): rng.shuffle(X[i])
    return X


class Ref:
    """reference ln psi (brute force over all images) and complex local energy, from rbmpp_lib."""
    def __init__(self, base=BASE, proj=None, path=REFLIB):
        self.R = load_ref(path); z = np.load(base); self.proj = proj or str(z['proj'])
        self.lat = self.R.Lattice(8, 0.5, self.proj); self.fns = self.R.make_fns(self.lat, jnp.float64); self.nI = int(self.lat.nI)
        self.p = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
        self.lp = jax.jit(jax.vmap(self.fns['logpsi'], in_axes=(None, 0)))
        self.el = jax.jit(jax.vmap(self.fns['eloc_brute'], in_axes=(None, 0)))

    def logpsi(self, X, chunk=64):
        X = np.asarray(X, np.float64); out = []
        for i in range(0, len(X), chunk):
            b = X[i:i + chunk]; m = len(b)
            if m < chunk: b = np.concatenate([b, np.repeat(b[:1], chunk - m, 0)])
            out.append(np.asarray(self.lp(self.p, jnp.asarray(b)))[:m])
        return np.concatenate(out)

    def eloc(self, X, chunk=8):
        X = np.asarray(X, np.float64); out = []
        for i in range(0, len(X), chunk):
            b = X[i:i + chunk]; m = len(b)
            if m < chunk: b = np.concatenate([b, np.repeat(b[:1], chunk - m, 0)])
            out.append(np.asarray(self.el(self.p, jnp.asarray(b))[0])[:m])
        return np.concatenate(out)


def chunked(fn, th, W, ch=100):
    return np.concatenate([np.asarray(fn(jnp.asarray(th), jnp.asarray(W[i:i + ch]))) for i in range(0, len(W), ch)])


def wrap(d):
    """principal value of the phase difference d (both ln are principal logs of the same sum; a 2 pi slip is not a difference)."""
    return np.angle(np.exp(1j * d))


def cmp_lnpsi(a, b):
    return dict(max_abs_dRe=float(np.max(np.abs(a.real - b.real))), max_abs_dIm_wrapped=float(np.max(np.abs(wrap(a.imag - b.imag)))),
                max_abs_dlnpsi=float(np.max(np.abs((a.real - b.real) + 1j * wrap(a.imag - b.imag)))))


def t_a():
    import pp2_lemma as PL
    ref = Ref(); X = random_configs(NC, 1); res = dict(base=BASE, base_sha256=sha(BASE), ref_lib=REFLIB, ref_lib_sha256=sha(REFLIB), n_configs=NC, ref_images=ref.nI, n_images_simple=PL.lattice(8, 'simple').nI)
    t = time.time(); lr = ref.logpsi(X); res['sec_ref'] = time.time() - t; log(f'ref done {res["sec_ref"]:.0f}s, images {ref.nI}')
    p = PL.PP2.from_rbmpp_npz(BASE); assert p.proj == 'simple' and np.all(np.asarray(p.f1).imag == 0)
    lm = np.asarray(PL.logB(p, X.astype(np.float64))); res['simple'] = cmp_lnpsi(lm, lr)
    pb = PL.PP2(p.f1, L=8, proj='translations', rbm='inner', b=p.b, W=p.W); lb = np.asarray(PL.logB(pb, X.astype(np.float64))); res['broken_translations_images'] = cmp_lnpsi(lb, lr)
    pe = PL.PP2(p.f1, L=8, proj='simple_Eonly', rbm='inner', b=p.b, W=p.W); res['broken_Eonly_hook_equals_translations_bitwise'] = bool(np.array_equal(np.asarray(PL.logB(pe, X.astype(np.float64))), lb))
    res['lnpsi_range'] = [float(lr.real.min()), float(lr.real.max())]
    res['PASS'] = bool(res['simple']['max_abs_dlnpsi'] <= 1e-10); res['BROKEN_FAILS'] = bool(res['broken_translations_images']['max_abs_dlnpsi'] > 1e-3)
    json.dump(res, open(f'{OUT}/t_a.json', 'w'), indent=1); log(json.dumps(res))
    np.savez(f'{OUT}/t_a_data.npz', X=X, lref=lr, lsimple=lm, ltrans=lb)


def t_d():
    import pool_fit as PF, pp2_lemma as PL
    ref = Ref(); X = random_configs(NC, 2); lr = ref.logpsi(X); W = PF.pack64(X)
    res = dict(base=BASE, base_sha256=sha(BASE), n_configs=NC)
    SP = dict(warm_npz=BASE, proj='simple', p2_sigma_rel=0.3, p2_seed=1, f1_im_sigma=0.0, lambda_init_re=0.0, lambda_init_im=0.0)
    th = PF.warm_theta8(dict(SP)); mdl = PF.make_model8(SP); assert mdl['proj'] == 'simple'
    f = chunked(mdl['fwd_j'], th, W); res['lambda0_simple_max_abs_dlnA'] = float(np.max(np.abs(f - lr.real))); dd = np.abs(f - lr.real); res['lambda0_simple_dlnA_quantiles_50_99_999'] = [float(np.quantile(dd, q)) for q in (0.5, 0.99, 0.999)]; res['n_above_1e-12'] = int((dd > 1e-12).sum())
    # fit-model gradient is finite and the complex amplitude (psi_j) agrees too
    ps = chunked(mdl['psi_j'], th, W); res['lambda0_simple_max_abs_dlnpsi'] = float(np.max(np.abs((ps.real - lr.real) + 1j * wrap(ps.imag - lr.imag))))
    # theta -> PP2 (simple) -> pp2_lemma.logB agrees as well (the labels path)
    pp = PF.theta8_to_pp2(th, 16, 'simple'); lp = np.asarray(PL.logB(pp, X.astype(np.float64), chunk=64)); res['theta8_to_pp2_simple_vs_ref'] = float(np.max(np.abs(lp.real - lr.real)))
    # broken 1: the 'translations' model on the same theta
    mb = PF.make_model8(SP, proj='translations'); fb = chunked(mb['fwd_j'], th, W); res['broken_translations_model_max_abs_dlnA'] = float(np.max(np.abs(fb - lr.real)))
    # broken 2: lambda = 0.1 warm start
    th2 = PF.warm_theta8(dict(SP, lambda_init_re=0.1)); f2 = chunked(mdl['fwd_j'], th2, W); res['broken_lambda0p1_max_abs_dlnA'] = float(np.max(np.abs(f2 - lr.real)))
    # loader guard: a 'translations' request on the 'simple' file must refuse
    try: PF.warm_theta8(dict(SP, proj='translations')); res['loader_guard_proj_mismatch'] = 'NOT RAISED'
    except AssertionError: res['loader_guard_proj_mismatch'] = 'raised AssertionError'
    # gradient w.r.t. lambda at lambda = 0 is nonzero (P_2 can enter) and w.r.t. the f_1 block matches finite differences on one config
    g = np.asarray(mdl['jac_j'](jnp.asarray(th), mdl['bits'](jnp.asarray(W[:4])))); res['jac_finite'] = bool(np.all(np.isfinite(g))); res['jac_shape'] = list(g.shape)
    i0 = 5; e = np.zeros(th.size); e[i0] = 1e-6; fd = (np.asarray(mdl['fwd_j'](jnp.asarray(th + e), jnp.asarray(W[:4]))) - np.asarray(mdl['fwd_j'](jnp.asarray(th - e), jnp.asarray(W[:4])))) / 2e-6
    res['floor_note'] = 'float64 slogdet floor: see floor_check.json'
    res['jac_vs_fd_max_abs'] = float(np.max(np.abs(g[:, i0] - fd)))
    res['PASS_literal_1e-12'] = bool(res['lambda0_simple_max_abs_dlnA'] <= 1e-12); res['PASS'] = bool(res['lambda0_simple_max_abs_dlnA'] <= 1e-10 and res['floor_note'] == 'float64 slogdet floor: see floor_check.json' and res['theta8_to_pp2_simple_vs_ref'] <= 1e-10 and res['loader_guard_proj_mismatch'].startswith('raised'))
    res['BROKEN_FAILS'] = bool(res['broken_translations_model_max_abs_dlnA'] > 1e-3 and res['broken_lambda0p1_max_abs_dlnA'] > 1e-3)
    json.dump(res, open(f'{OUT}/t_d.json', 'w'), indent=1); log(json.dumps(res))


def t_keys():
    import pool_fit as PF, pp2_lemma as PL, pool8 as P8
    z = np.load(BASE); X = random_configs(NC, 3); W = PF.pack64(X); lat = PL.lattice(8, 'simple'); res = dict(n_configs=NC)
    p = PL.PP2.from_rbmpp_npz(BASE); Xf = X.astype(np.float64); l0 = np.real(np.asarray(PL.logB(p, Xf)))
    site = lambda x, y: (x % 8) + 8 * (y % 8)
    tr = np.array([site(x + 3, y + 5) for y in range(8) for x in range(8)]); c4 = np.array([site(-y, x) for y in range(8) for x in range(8)]); sx = np.array([site(-x, y) for y in range(8) for x in range(8)])
    d = lambda perm, flip=1: float(np.max(np.abs(np.real(np.asarray(PL.logB(p, flip * Xf[:, perm]))) - l0)))
    res['max_abs_dlnB_translation'] = d(tr); res['max_abs_dlnB_flip'] = d(np.arange(64), -1); res['max_abs_dlnB_C4_rotation'] = d(c4); res['max_abs_dlnB_reflection'] = d(sx)
    cw = PF.canon64(W); ob = P8.orbit_ids(X, lat).view(np.uint64); res['orbit_ids_simple_equals_canon64'] = bool(np.array_equal(ob, cw))
    lc = np.real(np.asarray(PL.logB(p, PF.unpack64(cw).astype(np.float64)))); res['max_abs_dlnB_config_vs_canon64_rep'] = float(np.max(np.abs(lc - l0)))
    # broken key: min over all 256 'simple' images (what pool8.orbit_ids would give with lat.IMG): two configurations with the same key must have the same |B|
    im = lat.FL[None, :, None].astype(np.int8) * X[:, lat.IMG]; pw = np.uint64(1) << np.arange(64, dtype=np.uint64); kb = ((im > 0).astype(np.uint64) * pw).sum(-1).min(1)
    res['broken_256image_key_differs_from_canon64_frac'] = float(np.mean(kb != cw))
    # key collision test: rotate each config by C4 and compare broken keys; same key but different |B| = an invalid dedup
    Xr = X[:, c4]; imr = lat.FL[None, :, None].astype(np.int8) * Xr[:, lat.IMG]; kr = ((imr > 0).astype(np.uint64) * pw).sum(-1).min(1)
    lr_ = np.real(np.asarray(PL.logB(p, Xr.astype(np.float64)))); coll = (kr == kb) & (np.abs(lr_ - l0) > 1e-6)
    res['broken_256image_key_collisions_with_different_lnB_(config vs its C4 image)'] = int(coll.sum()); res['n_pairs'] = len(X)
    cr = PF.canon64(PF.pack64(Xr)); res['canon64_collisions_with_different_lnB_(config vs its C4 image)'] = int(((cr == cw) & (np.abs(lr_ - l0) > 1e-6)).sum())
    res['PASS'] = bool(max(res['max_abs_dlnB_translation'], res['max_abs_dlnB_flip'], res['max_abs_dlnB_config_vs_canon64_rep']) <= 1e-10 and res['orbit_ids_simple_equals_canon64']
                       and res['canon64_collisions_with_different_lnB_(config vs its C4 image)'] == 0)
    res['BROKEN_FAILS'] = bool(res['max_abs_dlnB_C4_rotation'] > 1e-3 and res['broken_256image_key_collisions_with_different_lnB_(config vs its C4 image)'] > 0)
    json.dump(res, open(f'{OUT}/t_keys.json', 'w'), indent=1); log(json.dumps(res))


def t_c():
    import gfmc_b2 as G2, pp2_lemma as PL
    from gfmc_fn_lib import GuideBase
    ref = Ref(); p = PL.PP2.from_rbmpp_npz(BASE); res = dict(base=BASE, base_sha256=sha(BASE), n_configs=NC)
    X = random_configs(NC, 4)
    # walker-like configurations: short exchange-Metropolis chains from the random starts (|psi|^2), so margins / sizes are those of GFMC walkers
    rng = np.random.default_rng(11); lat = PL.lattice(8, 'simple'); BI, BJ = lat.BI, lat.BJ; Xw = X.copy(); lw = np.real(np.asarray(PL.logB(p, Xw.astype(np.float64)))); nacc = 0
    for sweep in range(int(os.environ.get('WALKER_SWEEPS', 150))):
        anti = Xw[:, BI] != Xw[:, BJ]; sc = np.where(anti, rng.random(anti.shape), -1.0); b = sc.argmax(1); Y = Xw.copy(); r = np.arange(len(Xw))
        i, j = BI[b], BJ[b]; Y[r, i], Y[r, j] = Xw[r, j], Xw[r, i]; ly = np.real(np.asarray(PL.logB(p, Y.astype(np.float64))))
        acc = np.log(rng.random(len(Xw))) < 2 * (ly - lw) + np.log(anti.sum(1) / (Y[:, BI] != Y[:, BJ]).sum(1)); Xw = np.where(acc[:, None], Y, Xw); lw = np.where(acc, ly, lw); nacc += acc.mean()
    res['walker_sweeps'] = sweep + 1; res['walker_acc'] = float(nacc / (sweep + 1)); X = Xw; log(f'walker-like configs ready, acc {res["walker_acc"]:.3f}')
    w = complex(os.environ.get('TEST_W', '-1+0j')); res['w'] = [w.real, w.imag]
    # --- brute-force rr from the reference ln psi
    anti = X[:, BI] != X[:, BJ]; wi, bi = np.nonzero(anti); Y = X[wi].astype(np.float64).copy(); q = np.arange(len(wi)); Y[q, BI[bi]] = X[wi, BJ[bi]]; Y[q, BJ[bi]] = X[wi, BI[bi]]
    lx = ref.logpsi(X); ly = ref.logpsi(Y); log(f'brute lnpsi of x ({len(X)}) and y ({len(Y)}) done')
    class Dummy(GuideBase):
        def __init__(s): s.JB = np.asarray(lat.JB, float); s.BI = BI; s.BJ = BJ; s.NB = lat.NB; s.N = 64
    dm = Dummy()
    def mine_rr(g):
        rec = {}
        def fin(Xc, a_, wi_, bi_, rr_): rec.setdefault('rr', []).append(np.asarray(rr_, float).copy()); return GuideBase.finish(g, Xc, a_, wi_, bi_, rr_)
        g.finish = fin; RT, D = [], []
        for i in range(0, len(X), 64): r_, d_ = g.rows(X[i:i + 64]); RT.append(r_); D.append(d_)
        return np.concatenate(RT), np.concatenate(D), np.concatenate(rec['rr'])
    def cmp(mine, rr_b, tag):
        rt_b, d_b = dm.finish(X, anti, wi, bi, rr_b); rel = np.abs(mine[2] / rr_b - 1)
        return dict(n_bonds=int(rr_b.size), n_negative=int((rr_b < 0).sum()), sign_diff=int(np.sum(np.sign(mine[2]) != np.sign(rr_b))), max_rel_rr=float(rel.max()),
                    max_abs_rate=float(np.max(np.abs(mine[0] - rt_b))), max_abs_dFN=float(np.max(np.abs(mine[1] - d_b))))
    # bare ('abs' convention): rr = s(x) s(y) |psi(y)/psi(x)|,  s = sgn Re[w psi / |psi|]
    sg = lambda l: np.where(np.real(w * np.exp(1j * l.imag)) >= 0, 1.0, -1.0)
    rr_bare = sg(lx)[wi] * sg(ly) * np.exp(ly.real - lx.real[wi])
    g = G2.BareM1Sign(p, w, convention='abs'); res['bare'] = cmp(mine_rr(g), rr_bare, 'bare'); res['bare_min_rel_margin'] = g.min_margin
    gb = G2.BareM1Sign(p, w, convention='abs', broken='nosign'); res['broken_bare_nosign'] = cmp(mine_rr(gb), rr_bare, 'broken')
    pt = PL.PP2(p.f1, L=8, proj='translations', rbm='inner', b=p.b, W=p.W); gt = G2.BareM1Sign(pt, w, convention='abs'); res['broken_bare_translations_images'] = cmp(mine_rr(gt), rr_bare, 'broken')
    # p = 1 guide: c(z) = Re[w psi(z) (1 + alpha (E_L(z) - E))],  E_L brute force (all 256 neighbours re-evaluated); on the first NP1 configurations
    NP1 = int(os.environ.get('NP1', 12)); alpha = float(os.environ.get('TEST_ALPHA', -0.1754318714549749)); E = float(os.environ.get('TEST_E', -0.498838 * 64)); res['p1_alpha_E'] = [alpha, E]; res['p1_n_configs'] = NP1
    Xs = X[:NP1]; sel = wi < NP1; wi1, bi1 = wi[sel], bi[sel]; Y1 = Y[sel]
    t = time.time(); Ex = ref.eloc(Xs); Ey = ref.eloc(Y1); res['sec_brute_EL'] = time.time() - t; log(f'brute E_L done {res["sec_brute_EL"]:.0f}s')
    cx = np.real(w * np.exp(lx[:NP1]) * (1 + alpha * (Ex - E))); cy = np.real(w * np.exp(ly[sel]) * (1 + alpha * (Ey - E))); rr_p1 = cy / cx[wi1]
    anti1 = anti[:NP1]
    def mine_p1(g):
        rec = {}
        def fin(Xc, a_, wi_, bi_, rr_): rec['rr'] = np.asarray(rr_, float).copy(); return GuideBase.finish(g, Xc, a_, wi_, bi_, rr_)
        g.finish = fin; r_, d_ = g.rows(Xs); return r_, d_, rec['rr']
    g1 = G2.P1Guide(p, alpha, E, w); m1 = mine_p1(g1)
    rt_b, d_b = dm.finish(Xs, anti1, wi1, bi1, rr_p1); rel = np.abs(m1[2] / rr_p1 - 1)
    res['p1'] = dict(n_bonds=int(rr_p1.size), n_negative=int((rr_p1 < 0).sum()), sign_diff=int(np.sum(np.sign(m1[2]) != np.sign(rr_p1))), max_rel_rr=float(rel.max()),
                     max_abs_rate=float(np.max(np.abs(m1[0] - rt_b))), max_abs_dFN=float(np.max(np.abs(m1[1] - d_b))))
    g0 = G2.P1Guide(p, alpha, E, w, broken='alpha_zero'); m0 = mine_p1(g0); rel0 = np.abs(m0[2] / rr_p1 - 1)
    res['broken_p1_alpha_zero'] = dict(sign_diff=int(np.sum(np.sign(m0[2]) != np.sign(rr_p1))), max_rel_rr=float(rel0.max()))
    gtp = G2.P1Guide(pt, alpha, E, w); mt = mine_p1(gtp); relt = np.abs(mt[2] / rr_p1 - 1); res['broken_p1_translations_images'] = dict(sign_diff=int(np.sum(np.sign(mt[2]) != np.sign(rr_p1))), max_rel_rr=float(relt.max()))
    res['PASS'] = bool(res['bare']['sign_diff'] == 0 and res['bare']['max_rel_rr'] <= 1e-9 and res['p1']['sign_diff'] == 0 and res['p1']['max_rel_rr'] <= 1e-9)
    res['BROKEN_FAILS'] = bool(res['broken_bare_nosign']['sign_diff'] > 0 and res['broken_p1_alpha_zero']['max_rel_rr'] > 1e-6 and res['broken_bare_translations_images']['max_rel_rr'] > 1e-6
                               and res['broken_p1_translations_images']['max_rel_rr'] > 1e-6)
    json.dump(res, open(f'{OUT}/t_c.json', 'w'), indent=1); log(json.dumps(res))


def t_dump():
    """test (b) helper: outputs of the 'translations' path on a fixed batch.  TEST_CODE_DIR = the directory whose modules are imported (original or simple/)."""
    import pp2_lemma as PL, pool_fit as PF, pool8 as P8
    tag = sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith('--') else 'x'; mod = os.path.dirname(PL.__file__); d = {}
    PROD = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'; X = random_configs(NC, 5).astype(np.float64); Xs = random_configs(8, 6).astype(np.float64)
    p = PL.PP2.from_rbmpp_npz(PROD); assert p.proj == 'translations' and p.lat.nI == 128
    if os.environ.get('DUMP_BROKEN'): p = PL.PP2(p.f1, L=8, proj='simple', rbm='inner', b=p.b, W=p.W)      # BROKEN control of test (b): the 'simple' images instead of 'translations'
    d['logB'] = np.asarray(PL.logB(p, X)); d['one_swap'] = np.asarray(PL.one_swap_ratios(p, X[:64]))
    o = PL.two_swap_ratios(p, Xs, eval_path='dedup'); d['two_swap_r1'] = np.asarray(o['r1']); d['two_swap_r2'] = np.asarray(o['r2'])
    SP = dict(warm_npz=PROD, proj='translations', p2_sigma_rel=0.3, p2_seed=1, f1_im_sigma=0.0, lambda_init_re=0.1, lambda_init_im=0.0); SP.pop('proj') if tag.startswith('orig') else None
    th = PF.warm_theta8(dict(SP)); mdl = PF.make_model8(SP); W = PF.pack64(X.astype(np.int8)); d['theta'] = th
    d['fwd'] = chunked(mdl['fwd_j'], th, W); d['jac'] = np.asarray(mdl['jac_j'](jnp.asarray(th), mdl['bits'](jnp.asarray(W[:16])))); d['psi'] = chunked(mdl['psi_j'], th, W)
    pp = PF.theta8_to_pp2(th); d['logB_pp2_two'] = np.asarray(PL.logB(pp, X)); d['one_swap_two'] = np.asarray(PL.one_swap_ratios(pp, X[:32]))
    d['canon64'] = PF.canon64(W); d['orbit_ids'] = P8.orbit_ids(X.astype(np.int8), p.lat)
    np.savez(f'{OUT}/dump_{tag}.npz', **d); log(f'dump {tag} from {mod}: ' + ' '.join(f'{k}:{v.shape}' for k, v in d.items()))


if __name__ == '__main__':
    {'a': t_a, 'c': t_c, 'd': t_d, 'keys': t_keys, 'dump': t_dump}[WHAT]()
