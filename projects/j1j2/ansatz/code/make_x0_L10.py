"""make_x0_L10.py OUTDIR PARAMS [--n 1024 --pairs 4 --therm 300 --seed 20261208]: initial walkers X0_pair_j.npy (j = 0..pairs-1) for the 10x10 grades, drawn from
|B_0|^2 (B_0 = PARAMS, rbmpp npz) by the TRAINING code's own Metropolis sampler (rbmpp_lib.make_sampler: exchange moves along anti-aligned bonds, float32 acceptance,
N proposals per sweep; rbmpp_lib sha 0ce17b7b, the code that trained rbL10_prod).  pairs x n independent chains from random Sz = 0 starts, `therm` sweeps, then one
configuration per chain (no reuse across files: chain c goes to file c // n).  Checks written to x0_info.json: acceptance, E_L/N mean (rbmpp eloc, f64) per file
and its standard error over the n chains, the E_L/N trace every 50 sweeps on 256 chains (thermalisation, against B_0's training VMC -0.497267), sha256 per file.
rbmpp_lib is imported from $GK_RBLIB (default experiments/rbmpp_6x6)."""
import argparse, hashlib, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RBLIB = os.environ.get('GK_RBLIB', os.path.normpath(os.path.join(HERE, '..', '..', 'experiments', 'rbmpp_6x6')))
sys.path.insert(0, RBLIB)
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import rbmpp_lib as RL

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('params'); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--pairs', type=int, default=4)
ap.add_argument('--therm', type=int, default=300); ap.add_argument('--seed', type=int, default=20261208); ap.add_argument('--L', type=int, default=10)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
assert sha(RL.__file__).startswith('0ce17b7b'), sha(RL.__file__)
z = np.load(a.params); p = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
lat = RL.Lattice(a.L, 0.5, str(z['proj'])); N = lat.N
f64 = RL.make_fns(lat, jnp.float64, bool(z['rbm'])); f32 = RL.make_fns(lat, jnp.float32, bool(z['rbm']))
sw = RL.make_sampler(lat, f32); p32 = RL.to32(p); ev = jax.jit(jax.vmap(f64['eloc'], in_axes=(None, 0)))
C = a.n * a.pairs; S = RL.random_configs(N, C, a.seed); key = jax.random.PRNGKey(a.seed); t0 = time.time(); trace = []; accs = []
def eL(X):
    return np.concatenate([np.asarray(jnp.real(ev(p, jnp.asarray(X[i:i + 128], jnp.float64))[0])) for i in range(0, len(X), 128)]) / N
for it in range(a.therm):
    key, k = jax.random.split(key); S, acc = sw(p32, S, k, N); accs.append(float(acc))
    if (it + 1) % 50 == 0:
        e = eL(np.asarray(S)[:256]); trace.append(dict(sweep=it + 1, EL_site=float(e.mean()), se=float(e.std() / np.sqrt(len(e))), acc=float(acc), sec=time.time() - t0))
        print(f'PROGRESS x0 sweep {it + 1}/{a.therm} E_L/N(256 chains) {e.mean():.5f} +- {e.std() / 16:.5f} acc {acc:.3f} {time.time() - t0:.0f}s', flush=True)
X = np.asarray(S).astype(np.int8); assert X.shape == (C, N) and (X.sum(1) == 0).all()
info = dict(params=os.path.abspath(a.params), params_sha256=sha(a.params), rbmpp_lib_sha256=sha(RL.__file__), n=a.n, pairs=a.pairs, therm=a.therm, seed=a.seed,
            acc_last=accs[-1], trace=trace, files={}, sec=time.time() - t0, distinct=int(len(np.unique(X, axis=0))))
for j in range(a.pairs):
    Xj = X[j * a.n:(j + 1) * a.n]; f = os.path.join(a.out, f'X0_pair_{j}.npy'); np.save(f, Xj); e = eL(Xj)
    info['files'][f'X0_pair_{j}'] = dict(sha256=sha(f), EL_site_mean=float(e.mean()), EL_site_se=float(e.std() / np.sqrt(len(e))))
json.dump(info, open(os.path.join(a.out, 'x0_info.json'), 'w'), indent=1)
print('X0_DONE', json.dumps({k: (v['EL_site_mean'], v['EL_site_se']) for k, v in info['files'].items()}), 'distinct', info['distinct'], flush=True)
