"""cost_bench.py: 'simple' (256 images) vs 'translations' (128 images) wall time on the SAME s306 parameters, SAME batch, SAME machine, ONE thread, CPU.
Single-PP = the base itself; two-PP = warm theta8 (P_2 = P_1 + 0.3 rms noise, lam 0.1), the model class of the fit / labels / grade.
usage: JAX_PLATFORMS=cpu python cost_bench.py OUT.json [NB]"""
import sys, os, json, time, platform, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault('GFMC_M1_CODE', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/addon_10x10/m1_code')
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import pp2_lemma as PL, pool_fit as PF, b2_prep as B2, gfmc_b2 as G2
BASE = '/scratch/a/A.Otaifi/rbmpp8/rb8_retrain/s306/train/params_final.npz'
OUT = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 64
rng = np.random.default_rng(7); X = np.ones((NB, 64)); X[:, :32] = -1
for i in range(NB): rng.shuffle(X[i])
# walker-like: 40 exchange-Metropolis sweeps under |psi_simple|^2 so the anti-bond count / amplitudes are typical
p1s = PL.PP2.from_rbmpp_npz(BASE); lat = p1s.lat; BI, BJ = lat.BI, lat.BJ; lw = np.real(np.asarray(PL.logB(p1s, X)))
for _ in range(40):
    anti = X[:, BI] != X[:, BJ]; sc = np.where(anti, rng.random(anti.shape), -1.0); b = sc.argmax(1); Y = X.copy(); r = np.arange(NB); i, j = BI[b], BJ[b]; Y[r, i], Y[r, j] = X[r, j], X[r, i]
    ly = np.real(np.asarray(PL.logB(p1s, Y))); acc = np.log(rng.random(NB)) < 2 * (ly - lw) + np.log(anti.sum(1) / (Y[:, BI] != Y[:, BJ]).sum(1)); X = np.where(acc[:, None], Y, X); lw = np.where(acc, ly, lw)
n_anti = float((X[:, BI] != X[:, BJ]).sum(1).mean())
SP = dict(warm_npz=BASE, proj='simple', p2_sigma_rel=0.3, p2_seed=1, f1_im_sigma=0.0, lambda_init_re=0.1, lambda_init_im=0.0); th = PF.warm_theta8(dict(SP))
def pp(proj, two):
    q = PF.theta8_to_pp2(th, 16, proj)
    return q if two else PL.PP2(q.f1, L=8, proj=proj, rbm='inner', b=q.b, W=q.W)
def tm(fn, reps=3):
    fn(); ts = []
    for _ in range(reps): t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))
res = dict(host=platform.node(), nb_configs=NB, mean_anti_bonds=n_anti, load=os.getloadavg(), threads='1 (XLA intra_op 1, OMP 1)', jax_devices=str(jax.devices()), base_sha256=B2.sha(BASE))
w = -1.0 + 0j; EP = -0.498838 * 64; sign_cache = {}
for two in (False, True):
    for proj in ('translations', 'simple'):
        key = f'{"twoPP" if two else "onePP"}_{proj}'; p = pp(proj, two); r = {}
        Xs = X[:16]
        r['logB_s_per_config'] = tm(lambda: jax.block_until_ready(PL.logB(p, X, chunk=64))) / NB; print(key, 'logB', r['logB_s_per_config'], flush=True)
        r['one_swap_s_per_config'] = tm(lambda: jax.block_until_ready(PL.one_swap_ratios(p, X, walker_chunk=64))) / NB
        r['one_swap_s_per_bond'] = r['one_swap_s_per_config'] / n_anti; print(key, 'one_swap', r['one_swap_s_per_config'], flush=True)
        sg = B2.M1Sign(sign_params=pp(proj, False), guide=None, w=w)
        lab = B2.labels_m1(p, sg, 4.0, 1.22, EP, chunk=64)
        words = PF.pack64(X.astype(np.int8)); r['labels_s_per_x'] = tm(lambda: lab(words[:32]), 1) / 32; print(key, 'labels', r['labels_s_per_x'], flush=True)                                   # Labels8: fJ_fixed(at_y=False) (two-swap lemma path) + logB
        nbf = B2.NeighboursM1(p, sg); r['partners_s_per_x'] = tm(lambda: nbf(words[:32]), 1) / 32; print(key, 'partners', r['partners_s_per_x'], flush=True)
        mdl = PF.make_model8(dict(rbm_M=16), proj=proj); Wd = PF.pack64(X[:16].astype(np.int8)); thj = jnp.asarray(th)
        r['fit_fwd_s_per_config'] = tm(lambda: jax.block_until_ready(mdl['fwd_j'](thj, jnp.asarray(Wd)))) / 16
        print(key, 'fit_fwd', r['fit_fwd_s_per_config'], flush=True)
        r['fit_jac_s_per_config'] = tm(lambda: jax.block_until_ready(mdl['jac_j'](thj, mdl['bits'](jnp.asarray(Wd[:4])))), 1) / 4; print(key, 'fit_jac', r['fit_jac_s_per_config'], flush=True)
        gb = G2.BareM1Sign(pp(proj, two), w, convention='abs', walker_chunk=64); Xi = X.astype(np.int8); r['grade_bare_rows_s_per_walker'] = tm(lambda: gb.rows(Xi[:32]), 1) / 32; print(key, 'bare', r['grade_bare_rows_s_per_walker'], flush=True)
        g1 = G2.P1Guide(pp(proj, two), -0.1754, EP, w, chunk=64); r['grade_p1_rows_s_per_walker'] = tm(lambda: g1.rows(Xi[:32]), 1) / 32
        res[key] = r; print(key, {k: round(v, 6) for k, v in r.items()}, flush=True)
res['factor_simple_over_translations'] = {m: {k: res[f'{m}_simple'][k] / res[f'{m}_translations'][k] for k in res[f'{m}_simple']} for m in ('onePP', 'twoPP')}
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res['factor_simple_over_translations'], indent=1))
