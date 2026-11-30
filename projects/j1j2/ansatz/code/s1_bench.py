"""s1_bench.py: throughput probe: pp2_lemma.one_swap_ratios (f64, rb8_prod) on 1000 pool configs at several walker chunks (first chunk of each size = compile, excluded), + step time of the S1 net fit
(batch 1024, random inputs of the right shape). usage: python s1_bench.py OUT.json"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S, pp2_lemma as PL, jax, jax.numpy as jnp
res = dict(host=os.uname().nodename, devices=str(jax.devices()))
z = np.load(S.POOL); X = S.unpack_words(z['x'][:2000]).astype(np.float64); p = S.load_B0()
for ch in (125, 250, 500, 1000):
    PL.one_swap_ratios(p, X[1000:1000 + ch], 'f64', walker_chunk=ch, return_logB=True)[1].block_until_ready()
    t = time.time(); lB, r = PL.one_swap_ratios(p, X[:1000], 'f64', walker_chunk=ch, return_logB=True); r.block_until_ready(); dt = time.time() - t
    res[f'chunk{ch}'] = dict(sec=dt, calls_per_s=1000 / dt); print(ch, dt, 1000 / dt, flush=True)
# fit step
alpha, E, w = S.load_consts(); model = S.RatNet8(dt=jnp.float32); th, unr = S.init_flat(model, 8000)
rng = np.random.default_rng(0); lr = jnp.asarray(rng.normal(size=(1024, 256)) * 2); sg = jnp.asarray(rng.choice([-1, 1], (1024, 256)), jnp.int8)
Xb = jnp.asarray(X[:1024] if len(X) >= 1024 else X); tgt = jnp.zeros(1024)
def loss(t, lr, sg, X, y): return jnp.mean((model.apply({'params': unr(t)}, S.features(lr, sg, X, jnp.float32)) - y) ** 2)
g = jax.jit(jax.value_and_grad(loss)); g(th, lr, sg, Xb, tgt)[0].block_until_ready()
t = time.time()
for _ in range(100): v, gr = g(th, lr, sg, Xb, tgt)
gr.block_until_ready(); res['fit_step_s'] = (time.time() - t) / 100; print('fit step', res['fit_step_s'], flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
