"""s2_fit.py (ROUND 2; derived from s1_fit.py, same recipe, same inputs, same weights): fit net_2 (RatNet8 'lse_lin') to c2 = ln|psi_2/B_0| = r_1(x) + ln|u_2(x)|, u_2 = 1 + alpha_2 (E_L[psi_1] - E_2) (s2_lib.round2_step),
E_L[psi_1] from s2_targets.py (spec keys s2dir, consts2 = psi_1 constants json with alpha, E); inputs lr/sg/words/ho/chain/src/lnB from the stage-1 targets dir (spec key targets), weights Wtr/Who = the stage-1 weights.npz (spec key weights; identical rows and held-out split, so the held-out errors of round 1 and 2 are comparable).
Original s2_fit.py docstring follows.
s2_fit.py: fit the 8x8 S1 copy r(x) (RatNet8 = ratnet 'lse_lin', lin_s1 recipe) to the E1 log step c1 on the stored pool targets (s1_targets.py output).
usage: python s2_fit.py OUTDIR SPEC.json     spec keys: targets (dir), seed, net_seed (8000), steps (55000), mb (1024), lr (1e-3), warmup (200), end_frac (0.02), clip (1.0), ho_every (500), ckpt_every (2000), shuffle (bool; BROKEN arm), name
Recipe = ratnet lin_s1 (STORAGE_PROBLEM.md FIX D): Adam lr 1e-3, warmup 200, cosine to 2%, global-norm clip 1.0, 1024 rows/step, 55000 steps, net_seed 8000, float32 network (linear-channel sum in float32), output layer 0 at init.
Rows: TAIL (pool_s2b decades -2..-9, held out by pool 'ho') + BULK (pool_x beta=1 draws, decades >= -1, held out by file 36-40); see s1_weights.py.  Loss: mean over a minibatch of (r(x) - c1(x))^2, rows drawn with probability W_i (the FN-mixed weights, s1_8x8_lib.fn_weights: ~ |B_0|^2 |u| = |g S1|) from the training rows (pool 'ho' False): importance resampling, so the minibatch mean estimates
 the W-weighted mean square, the same quantity as the gate (held-out rows, held-out weights).  shuffle=True (BROKEN): the inputs (lr, sg, spins) of row i are those of a random row of the same pool decade; target and weights stay row i.
Writes OUTDIR: progress.txt (PROGRESS every 100 steps, HO every ho_every, GATE_S1 at the end), theta_last.npy (flat float32), ckpt.npz (resume), r_all.npy (float32, r on every target row), fit_result.json, weights.npz."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S
import jax, jax.numpy as jnp
OUT = sys.argv[1]; sp = json.load(open(sys.argv[2])); os.makedirs(OUT, exist_ok=True)
T = sp['targets']; steps = int(sp.get('steps', 55000)); mb = int(sp.get('mb', 1024)); lr0 = float(sp.get('lr', 1e-3)); wu = int(sp.get('warmup', 200)); endf = float(sp.get('end_frac', 0.02)); clipn = float(sp.get('clip', 1.0))
ho_every = int(sp.get('ho_every', 500)); ck_every = int(sp.get('ckpt_every', 2000)); shuffle = bool(sp.get('shuffle', False)); name = sp.get('name', 'S1fit'); net_seed = int(sp.get('net_seed', 8000))
t0 = time.time(); pf = open(f'{OUT}/progress.txt', 'a')
def log(m): s = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}'; pf.write(s + '\n'); pf.flush(); print(s, flush=True)
log(f'PROGRESS [s2_fit {name}] start host {os.uname().nodename} devices {jax.devices()} steps {steps} shuffle {shuffle} targets {T}')
meta = json.load(open(f'{T}/meta.json')); SUB = np.load(sp['subsample']) if sp.get('subsample') else None; IDX = SUB['idx'] if SUB is not None else slice(None)
L_ = lambda k: np.load(f'{T}/{k}.npy', mmap_mode='r')[IDX]
import s2_lib
n = len(L_('pool_row')); log(f'PROGRESS rows {n} (subsample {sp.get("subsample")}, seed {None if SUB is None else int(SUB["seed"])})'); K2 = json.load(open(sp['consts2'])); EL1 = np.load(f"{sp['s2dir']}/EL1.npy"); R1 = np.load(f"{sp['s2dir']}/r1x.npy"); assert EL1.shape == (n,) and R1.shape == (n,)
c1, U2 = s2_lib.round2_step(EL1, R1, float(K2['alpha']), float(K2['E'])); assert np.all(np.isfinite(c1)), int((~np.isfinite(c1)).sum()); ho = L_('ho'); chain = L_('chain'); src = L_('src'); lnB = L_('lnB'); med = float(meta['med2lnB'])
dec = S.decades_of(lnB, chain, med)
ZW = np.load(sp['weights']); Wtr, Who = ZW['Wtr'][IDX], ZW['Who'][IDX]; assert np.array_equal(ZW['ho'][IDX], ho)
if SUB is not None: Wtr = Wtr / SUB['p']; Who = Who / SUB['p']; Wtr = Wtr / Wtr.sum(); Who = Who / Who.sum()   # Horvitz-Thompson weights W/p, renormalised per split
info_tr = info_ho = {}
ess = lambda W: float(1.0 / np.sum(W ** 2))
np.savez(f'{OUT}/c2_all.npz', c2=c1, EL1=EL1, r1=R1, u2=U2)
bulk_share = float(Wtr[src == 1].sum()); log(f'PROGRESS weights: n {n} train {int((~ho).sum())} ho {int(ho.sum())}; Kish ESS train {ess(Wtr):.0f} ho {ess(Who):.0f}; rms_w(c1) train {np.sqrt(np.sum(Wtr * c1 ** 2)):.5f} ho {np.sqrt(np.sum(Who * c1 ** 2)):.5f}; bulk (decades >= -1) weight share train {bulk_share:.3f} ho {float(Who[src == 1].sum()):.3f}')
log(f'PROGRESS round-2 target: alpha2 {K2["alpha"]} E2 {K2["E"]}; rms_w(c2 - r1) = rms_w(ln|u2|) ho {np.sqrt(np.sum(Who * (c1 - R1) ** 2)):.5f}; frac u2<0 {float(np.mean(U2 < 0)):.2e}')
smap = S.within_decade_perm(dec, 1234) if shuffle else np.arange(n)
lr_d = jnp.asarray(np.load(f'{T}/lr.npy', mmap_mode='r')[IDX], jnp.float32); sg_d = jnp.asarray(np.load(f'{T}/sg.npy', mmap_mode='r')[IDX]); wd_d = jnp.asarray(np.load(f'{T}/words.npy', mmap_mode='r')[IDX])
c1_d = jnp.asarray(c1, jnp.float32); smap_d = jnp.asarray(smap, jnp.int32); cdf = jnp.asarray(np.cumsum(Wtr) / Wtr.sum(), jnp.float64)
ho_idx = np.nonzero(ho)[0]; Who_ho = Who[ho_idx]; ho_idx_d = jnp.asarray(ho_idx, jnp.int32)
model = S.RatNet8(dt=jnp.float32); theta, unravel = S.init_flat(model, net_seed); npar = int(theta.size); log(f'PROGRESS params {npar}')
def r_rows(th, idx, D):
    lr_, sg_, wd_, smap_ = D; src = smap_[idx]; return model.apply({'params': unravel(th)}, S.features(lr_[src], sg_[src], S.bits_pm(wd_[src]), jnp.float32))
DATA = (lr_d, sg_d, wd_d, smap_d)      # passed as ARGUMENTS (closing over them embeds 1.4 GB constants in the jit: host OOM)
@jax.jit
def step_fn(th, m, v, t, key, D, cdf_, c1_):
    key, k = jax.random.split(key); idx = jnp.minimum(jnp.searchsorted(cdf_, jax.random.uniform(k, (mb,), jnp.float64)), n - 1)
    loss, g = jax.value_and_grad(lambda q: jnp.mean((r_rows(q, idx, D) - c1_[idx]) ** 2))(th)
    gn = jnp.sqrt(jnp.sum(g ** 2)); g = g * jnp.minimum(1.0, clipn / (gn + 1e-12))
    lr_t = lr0 * jnp.where(t < wu, (t + 1) / wu, endf + (1 - endf) * 0.5 * (1 + jnp.cos(jnp.pi * (t - wu) / jnp.maximum(1, steps - wu))))
    m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2; mh = m / (1 - 0.9 ** (t + 1)); vh = v / (1 - 0.999 ** (t + 1))
    return th - lr_t * mh / (jnp.sqrt(vh) + 1e-8), m, v, key, loss, gn
@jax.jit
def r_chunk(th, idx, D): return r_rows(th, idx, D)
def r_all_rows(th, idx_all, ch=4096):
    out = []
    for i in range(0, len(idx_all), ch):
        q = idx_all[i:i + ch]; k = len(q); q = np.concatenate([q, np.repeat(q[:1], ch - k)]) if k < ch else q
        out.append(np.asarray(r_chunk(th, jnp.asarray(q, jnp.int32), DATA))[:k])
    return np.concatenate(out).astype(np.float64)
def ho_metrics(th):
    r = r_all_rows(th, ho_idx); e = r - c1[ho_idx]; rms = float(np.sqrt(np.sum(Who_ho * e ** 2))); base = float(np.sqrt(np.sum(Who_ho * c1[ho_idx] ** 2)))
    return rms, base, r
m = jnp.zeros_like(theta); v = jnp.zeros_like(theta); key = jax.random.PRNGKey(sp.get('seed', 1)); t_start = 0
if os.path.exists(f'{OUT}/ckpt.npz'):
    c = np.load(f'{OUT}/ckpt.npz'); theta, m, v = jnp.asarray(c['theta']), jnp.asarray(c['m']), jnp.asarray(c['v']); key = jnp.asarray(c['key']); t_start = int(c['t']); log(f'PROGRESS resume at step {t_start}')
rms0, base0, _ = ho_metrics(theta); log(f'HO step {t_start} rms_w_ho {rms0:.6f} (r = c1 baseline {base0:.6f})'); curve = [(t_start, rms0)]
tl = time.time(); acc = []; secs = []
for t in range(t_start, steps):
    theta, m, v, key, loss, gn = step_fn(theta, m, v, jnp.asarray(t, jnp.int32), key, DATA, cdf, c1_d); acc.append(loss)
    if (t + 1) % 100 == 0:
        la = float(np.mean([float(a) for a in acc])); acc = []; dt = (time.time() - tl) / 100; tl = time.time(); secs.append(dt)
        log(f'PROGRESS step {t + 1}/{steps} train_loss {la:.4e} gnorm {float(gn):.3e} s/step {dt:.4f}')
        if not np.isfinite(la): log('FAILED non-finite loss'); sys.exit(6)
    if (t + 1) % ho_every == 0 or t + 1 == steps:
        rms, base, _ = ho_metrics(theta); curve.append((t + 1, rms)); log(f'HO step {t + 1} rms_w_ho {rms:.6f} (baseline {base:.6f}, ratio {rms / base:.4f})')
    if (t + 1) % ck_every == 0 or t + 1 == steps:
        np.savez(f'{OUT}/ckpt.tmp.npz', theta=np.asarray(theta), m=np.asarray(m), v=np.asarray(v), key=np.asarray(key), t=t + 1); os.replace(f'{OUT}/ckpt.tmp.npz', f'{OUT}/ckpt.npz')
np.save(f'{OUT}/theta_last.npy', np.asarray(theta, np.float32))
rms, base, rho = ho_metrics(theta); r_all = r_all_rows(theta, np.arange(n)); np.save(f'{OUT}/r_all.npy', r_all.astype(np.float32))
e_all = r_all - c1; decs = np.unique(dec); bydec = {int(d): dict(rms_ho=float(np.sqrt(np.mean(e_all[ho & (dec == d)] ** 2))), n_ho=int((ho & (dec == d)).sum()), rms_c1=float(np.sqrt(np.mean(c1[ho & (dec == d)] ** 2)))) for d in decs}
res = dict(name=name, steps=steps, shuffle=shuffle, npar=npar, rms_w_ho=rms, rms_w_ho_baseline_r0=base, ratio=rms / base, rms_w_train=float(np.sqrt(np.sum(Wtr * e_all ** 2))), median_s_per_step=float(np.median(secs)) if secs else None,
           ho_curve=curve, by_decade=bydec, ess_train=ess(Wtr), ess_ho=ess(Who), weights_info_ho={str(k): v for k, v in info_ho.items()}, weights_info_train={str(k): v for k, v in info_tr.items()}, bulk_share_train=bulk_share, wall_s=time.time() - t0, theta_sha256=S.sha256(f'{OUT}/theta_last.npy'))
json.dump(res, open(f'{OUT}/fit_result.json', 'w'), indent=1)
log(f'GATE_S2 name={name} rms_w_ho={rms:.6f} baseline_r0={base:.6f} ratio={rms / base:.4f} rms_w_train={res["rms_w_train"]:.6f} steps={steps} shuffle={shuffle}')
