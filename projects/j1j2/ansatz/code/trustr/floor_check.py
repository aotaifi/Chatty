"""floor_check.py: is 1e-12 on ln|B| reachable at all?  Pairwise agreement of independent float64 evaluators (slogdet of ill-conditioned 32x32 blocks): pool_fit.make_model8 vs pp2_lemma.logB vs rbmpp_lib."""
import sys, os, json, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], 'none']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import test_simple as T, pool_fit as PF, pp2_lemma as PL, jax.numpy as jnp
res = {}; X = T.random_configs(500, 2); W = PF.pack64(X)
for name, base, proj in (('s306_simple', T.BASE, 'simple'), ('rb8_prod_translations', '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz', 'translations')):
    ref = T.Ref(base, proj); lr = ref.logpsi(X).real
    SP = dict(warm_npz=base, proj=proj, p2_sigma_rel=0.3, p2_seed=1, lambda_init_re=0.0, lambda_init_im=0.0); th = PF.warm_theta8(dict(SP)); mdl = PF.make_model8(SP)
    m8 = T.chunked(mdl['fwd_j'], th, W); p = PL.PP2.from_rbmpp_npz(base); pl = np.real(np.asarray(PL.logB(p, X.astype(np.float64), chunk=64)))
    res[name] = dict(model8_vs_ref=float(np.max(np.abs(m8 - lr))), pp2_vs_ref=float(np.max(np.abs(pl - lr))), model8_vs_pp2=float(np.max(np.abs(m8 - pl))),
                     median_model8_vs_ref=float(np.median(np.abs(m8 - lr))), n=len(X))
    print(name, res[name], flush=True)
json.dump(res, open(sys.argv[1] + '/floor_check.json', 'w'), indent=1)
