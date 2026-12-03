"""exp1_c0_fit.py (experiment 1 round 1): fit the REACH-0 copy net(spins) (exp1_c0_net.NetModule; PLACEHOLDER architecture until the 6x6 worker names the real one) to c1 = ln|u_S| on the pool rows of exp1_targets.py.
= s1_fit.py with the ratio inputs REMOVED: the network sees the 64 spins only.  Recipe as s1_fit.py (STORAGE FIX D / lin_s1): Adam lr 1e-3, warmup 200, cosine to 2%, clip 1.0, 1024 rows/step drawn ~ W_train, float32, head ZERO at init.
usage: python exp1_c0_fit.py OUTDIR SPEC.json   spec keys: targets (exp1_targets.py dir), consts (consts.json of S: alpha, E), seed, net_seed, steps (55000), mb (1024), lr, warmup, end_frac, clip, ho_every, ckpt_every, shuffle (BROKEN arm: spins of row i taken from a random row of the same decade), name, net_theta0 (optional init npy)
Targets/weights: c1 = ln|1 + alpha_S (EL - E_S)|; weights s1_weights.fn_weights for |S|^2 |u_S| on the S1 pool: c1_eff = c1 + 2 (Re ln S - lnB_0) (see exp1_linshare.py).  Held-out = pool 'ho' rows; gate = held-out W-weighted rms of net - c1 against net = 0.
Writes OUTDIR: progress.txt (PROGRESS/HO lines, final GATE_C0), theta_last.npy (flat float32, the C0Net/--theta file), ckpt.npz (resume), fit_result.json."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import exp1_c0_net as C0M
import jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
OUT = sys.argv[1]; sp = json.load(open(sys.argv[2])); os.makedirs(OUT, exist_ok=True)
T = sp['targets']; steps = int(sp.get('steps', 55000)); mb = int(sp.get('mb', 1024)); lr0 = float(sp.get('lr', 1e-3)); wu = int(sp.get('warmup', 200)); endf = float(sp.get('end_frac', 0.02)); clipn = float(sp.get('clip', 1.0))
ho_every = int(sp.get('ho_every', 500)); ck_every = int(sp.get('ckpt_every', 2000)); shuffle = bool(sp.get('shuffle', False)); name = sp.get('name', 'C0fit'); net_seed = int(sp.get('net_seed', 8000))
t0 = time.time(); pf = open(f'{OUT}/progress.txt', 'a')
def log(m): s = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}'; pf.write(s + '\n'); pf.flush(); print(s, flush=True)
cj = json.load(open(sp['consts'])); alpha, E = float(cj['alpha']), float(cj['E'])
POOLT = os.environ.get('EXP1_POOL_TARGETS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'); meta = json.load(open(f'{POOLT}/meta.json')); betas = np.load(meta['pool'])['betas']; m_d = {int(k): v for k, v in meta['px_decade_counts'].items()}
L_ = lambda k: np.load(f'{T}/{k}.npy'); words, ho, chain, src, lnB, lS, EL = [L_(k) for k in ('words', 'ho', 'chain', 'src', 'lnB', 'lBreS', 'EL')]; n = len(words)
c1 = np.log(np.abs(1.0 + alpha * (EL - E))); assert np.all(np.isfinite(c1)); dec = np.floor((2 * lnB - meta['med2lnB']) / np.log(10.0)).astype(np.int64); c1e = c1 + 2 * (lS - lnB)
Wtr, info_tr = S.fn_weights(lnB, chain, betas, dec, c1e, ~ho, src, m_d); Who, info_ho = S.fn_weights(lnB, chain, betas, dec, c1e, ho, src, m_d)
log(f'PROGRESS [exp1_c0_fit {name}] devices {jax.devices()} steps {steps} shuffle {shuffle} arch {C0M.ARCH} alpha {alpha} E {E} n {n} ho {int(ho.sum())}; rms_w(c1) ho {np.sqrt(np.sum(Who * c1 ** 2)):.5f}; Kish ESS train {1 / np.sum(Wtr ** 2):.0f}')
smap = S.within_decade_perm(dec, 1234) if shuffle else np.arange(n)
X_d = jnp.asarray(S.unpack_words(words).astype(np.float32)); c1_d = jnp.asarray(c1, jnp.float32); smap_d = jnp.asarray(smap, jnp.int32); cdf = jnp.asarray(np.cumsum(Wtr) / Wtr.sum(), jnp.float64)
ho_idx = np.nonzero(ho)[0]; Who_ho = Who[ho_idx]
mod = C0M.NetModule(); p0 = mod.init(jax.random.PRNGKey(net_seed), jnp.zeros((2, 64), jnp.float32))['params']; theta, unravel = ravel_pytree(p0)
if sp.get('net_theta0'): theta = jnp.asarray(np.load(sp['net_theta0']), jnp.float32)
npar = int(theta.size); log(f'PROGRESS params {npar}')
net_rows = lambda th, idx, X, smap_: mod.apply({'params': unravel(th)}, X[smap_[idx]])
@jax.jit
def step_fn(th, m, v, t, key, X, smap_, cdf_, c1_):
    key, k = jax.random.split(key); idx = jnp.minimum(jnp.searchsorted(cdf_, jax.random.uniform(k, (mb,), jnp.float64)), n - 1)
    loss, g = jax.value_and_grad(lambda q: jnp.mean((net_rows(q, idx, X, smap_) - c1_[idx]) ** 2))(th)
    gn = jnp.sqrt(jnp.sum(g ** 2)); g = g * jnp.minimum(1.0, clipn / (gn + 1e-12))
    lr_t = lr0 * jnp.where(t < wu, (t + 1) / wu, endf + (1 - endf) * 0.5 * (1 + jnp.cos(jnp.pi * (t - wu) / jnp.maximum(1, steps - wu))))
    m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2; mh = m / (1 - 0.9 ** (t + 1)); vh = v / (1 - 0.999 ** (t + 1))
    return th - lr_t * mh / (jnp.sqrt(vh) + 1e-8), m, v, key, loss, gn
@jax.jit
def r_chunk(th, idx, X, smap_): return net_rows(th, idx, X, smap_)
def r_all(th, ids, ch=4096):
    out = []
    for i in range(0, len(ids), ch):
        q = ids[i:i + ch]; k = len(q); q = np.concatenate([q, np.repeat(q[:1], ch - k)]) if k < ch else q
        out.append(np.asarray(r_chunk(th, jnp.asarray(q, jnp.int32), X_d, jnp.arange(n, dtype=jnp.int32)))[:k])       # evaluation always on the TRUE spins of the row
    return np.concatenate(out).astype(np.float64)
def ho_metrics(th):
    e = r_all(th, ho_idx) - c1[ho_idx]; return float(np.sqrt(np.sum(Who_ho * e ** 2))), float(np.sqrt(np.sum(Who_ho * c1[ho_idx] ** 2)))
m = jnp.zeros_like(theta); v = jnp.zeros_like(theta); key = jax.random.PRNGKey(sp.get('seed', 1)); t_start = 0
if os.path.exists(f'{OUT}/ckpt.npz'):
    c = np.load(f'{OUT}/ckpt.npz'); theta, m, v = jnp.asarray(c['theta']), jnp.asarray(c['m']), jnp.asarray(c['v']); key = jnp.asarray(c['key']); t_start = int(c['t']); log(f'PROGRESS resume at step {t_start}')
rms0, base = ho_metrics(theta); log(f'HO step {t_start} rms_w_ho {rms0:.6f} (net = 0 baseline {base:.6f})'); curve = [(t_start, rms0)]; tl = time.time(); acc = []; secs = []
for t in range(t_start, steps):
    theta, m, v, key, loss, gn = step_fn(theta, m, v, jnp.asarray(t, jnp.int32), key, X_d, smap_d, cdf, c1_d); acc.append(loss)
    if (t + 1) % 100 == 0:
        la = float(np.mean([float(a) for a in acc])); acc = []; dt = (time.time() - tl) / 100; tl = time.time(); secs.append(dt); log(f'PROGRESS step {t + 1}/{steps} train_loss {la:.4e} gnorm {float(gn):.3e} s/step {dt:.4f}')
        if not np.isfinite(la): log('FAILED non-finite loss'); sys.exit(6)
    if (t + 1) % ho_every == 0 or t + 1 == steps: rms, base = ho_metrics(theta); curve.append((t + 1, rms)); log(f'HO step {t + 1} rms_w_ho {rms:.6f} (baseline {base:.6f}, ratio {rms / base:.4f})')
    if (t + 1) % ck_every == 0 or t + 1 == steps: np.savez(f'{OUT}/ckpt.tmp.npz', theta=np.asarray(theta), m=np.asarray(m), v=np.asarray(v), key=np.asarray(key), t=t + 1); os.replace(f'{OUT}/ckpt.tmp.npz', f'{OUT}/ckpt.npz')
np.save(f'{OUT}/theta_last.npy', np.asarray(theta, np.float32)); rms, base = ho_metrics(theta)
json.dump(dict(name=name, arch=C0M.ARCH, steps=steps, shuffle=shuffle, npar=npar, rms_w_ho=rms, rms_w_ho_baseline=base, ratio=rms / base, ho_curve=curve, median_s_per_step=float(np.median(secs)) if secs else None, wall_s=time.time() - t0), open(f'{OUT}/fit_result.json', 'w'), indent=1)
log(f'GATE_C0 name={name} rms_w_ho={rms:.6f} baseline={base:.6f} ratio={rms / base:.4f} steps={steps} shuffle={shuffle}')
