"""s3_fit.py OUTDIR SPEC.json: fit d_k (round k of the poor-start stored loop, AMENDMENT 5) to the LINEAR signed target a_k = alpha_k (E_L[psi_{k-1}] - E_k), t_k = 1 + d_k.
Class: s1_8x8_lib.RatNet8 ('lse_lin', the S1 inputs: spins, ln|B_0(y_b)/B_0(x)|, s(x)s(y_b)), float32, output layer LINEAR and zero at init (net_seed): d_k = 0 at the start.  Recipe = s2_fit (lin_s1):
Adam lr 1e-3, warmup 200, cosine to 2%, global-norm clip 1.0, mb 1024 rows drawn with probability W_k(train).  Earlier d_j are not touched (they enter only through E_L[psi_{k-1}] and W_k).
WEIGHTS: W_k = W_0 |psi_{k-1}/B_0|^2, renormalised per split (train / held-out), W_0 = Born weights of B_0 on the pool rows (spec 'weights' npz: Wtr, Who, ho; with 'born_from_c1' = c1.npy the
  given W are FN-mixed |B_0|^2 |u_1| weights (s1_weights) and are divided by |u_1| = exp(c1) first), |psi_{k-1}/B_0| = exp(lnpsi_rel) from s3_targets; a subsample's p divides W (Horvitz-Thompson).
LOSS (per minibatch): mean (d - a)^2 / v + lambda ||theta - theta_0||^2,  v = sum_train W_k a^2 (= rms_w(a)^2 on the training split), theta_0 = the zero-output init (d_k == 0 there).
  So lambda is in units of the normalised mean square error per unit squared parameter distance from the zero-output start; lambda scanned over spec 'lams' (default 0,1e-4,1e-3,1e-2), the one with the
  smallest held-out rms_w wins.  (theta_0, not theta = 0: theta = 0 also gives d = 0 but kills the hidden layers; spec 'anchor': 'init' (default) | 'origin'.)
eps_k = rms_w_ho(d_k - a_k) / rms_w_ho(a_k) under W_k (held-out split).  Also: Born weight (W_k) of t_k < 0 and of u_k = 1 + a_k < 0, each split.
spec keys: inputs (dir: lr.npy, sg.npy, words.npy), weights, born_from_c1 (opt), subsample (opt: npz idx, p into inputs/weights rows), targets (s3_targets out dir, rows = subsample order) + consts_k (json alpha, E),
  optional 'target': lanczos | nsum_on | nsum_off (reads targets/target_<name>.npy written by s3_targets --sign nsum; absent = a_k from EL as before; the u_k columns below then mean 1 + target),
  or synthetic (npy target a, rows = subsample order; lnpsi_rel = 0); lams, steps (55000), mb, lr, warmup, end_frac, clip, ho_every, net_seed (8000), seed, anchor, name, shuffle_target (BROKEN: target permuted over rows).
Writes OUTDIR/lam_<l>/{theta_last.npy, progress.txt}, theta_best.npy, d_all.npy (float32 d_k on every row, best lambda), fit_result.json; last lines 'GATE_S3FIT ...' and 'COST stage fit ...'."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S, s3_lib as L3
import jax, jax.numpy as jnp
OUT = sys.argv[1]; sp = json.load(open(sys.argv[2])); os.makedirs(OUT, exist_ok=True)
T_WALL = time.time(); pf = open(f'{OUT}/progress.txt', 'a')
def log(m): s = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}'; pf.write(s + '\n'); pf.flush(); print(s, flush=True)
steps = int(sp.get('steps', 55000)); mb = int(sp.get('mb', 1024)); lr0 = float(sp.get('lr', 1e-3)); wu = int(sp.get('warmup', 200)); endf = float(sp.get('end_frac', 0.02)); clipn = float(sp.get('clip', 1.0))
ho_every = int(sp.get('ho_every', 500)); net_seed = int(sp.get('net_seed', 8000)); lams = [float(x) for x in sp.get('lams', [0.0, 1e-4, 1e-3, 1e-2])]; anchor = sp.get('anchor', 'init'); name = sp.get('name', 'd_k')
log(f'PROGRESS [s3_fit {name}] start {L3.device_line()} steps {steps} lams {lams} anchor {anchor}')
SUB = np.load(sp['subsample']) if sp.get('subsample') else None; IDX = np.sort(SUB['idx']) if SUB is not None else None
if SUB is not None: assert np.array_equal(IDX, SUB['idx']), 'subsample idx must be sorted (targets rows follow it)'
I = sp['inputs']; ld = lambda k: (np.load(f'{I}/{k}.npy', mmap_mode='r')[IDX] if IDX is not None else np.load(f'{I}/{k}.npy'))
ZW = np.load(sp['weights']); sel = (lambda v: v[IDX]) if IDX is not None else (lambda v: v)
Wtr, Who, ho = sel(ZW['Wtr']).astype(np.float64), sel(ZW['Who']).astype(np.float64), sel(ZW['ho']).astype(bool); n = len(ho)
if sp.get('born_from_c1'): u1 = np.exp(sel(np.load(sp['born_from_c1'], mmap_mode='r')).astype(np.float64)); Wtr = Wtr / u1; Who = Who / u1
if SUB is not None: Wtr = Wtr / SUB['p']; Who = Who / SUB['p']
if sp.get('synthetic'):
    a_t = np.load(sp['synthetic']).astype(np.float64); lnrel = np.zeros(n); K = dict(alpha=None, E=None)
else:
    K = json.load(open(sp['consts_k'])); EL = np.load(f"{sp['targets']}/EL.npy"); lnrel = np.load(f"{sp['targets']}/lnpsi_rel.npy"); a_t, _ = L3.step_k(EL, K['alpha'], K['E'])
    if sp.get('target'):   # s3_targets --sign nsum files: 'lanczos' (= a_t above), 'nsum_on' (s_flip |u_k| - 1), 'nsum_off' (|u_k| - 1); STORAGE amendment 6
        a_t = np.load(f"{sp['targets']}/target_{sp['target']}.npy").astype(np.float64); log(f"PROGRESS target file target_{sp['target']}.npy (t_k = 1 + target; t_k < 0 = stored flip)")
assert a_t.shape == (n,) and np.all(np.isfinite(a_t)), (a_t.shape, n)
if sp.get('shuffle_target'): a_t = a_t[np.random.default_rng(1234).permutation(n)]; log('PROGRESS BROKEN: target permuted over rows')
rw = np.exp(2.0 * (lnrel - lnrel.max())); W0tr, W0ho = Wtr / Wtr.sum(), Who / Who.sum(); Wtr = W0tr * rw; Wtr /= Wtr.sum(); Who = W0ho * rw; Who /= Who.sum()
ess = lambda W: float(1.0 / np.sum(W ** 2)); rmsw = lambda W, e: float(np.sqrt(np.sum(W * e ** 2)))
v = rmsw(Wtr, a_t) ** 2; base_ho = rmsw(Who, a_t)
log(f'PROGRESS rows {n} train {int((~ho).sum())} ho {int(ho.sum())}; Kish ESS W_0 train {ess(W0tr):.0f} ho {ess(W0ho):.0f}; W_k train {ess(Wtr):.0f} ho {ess(Who):.0f} (share {ess(Wtr) / ess(W0tr):.3f} / {ess(Who) / ess(W0ho):.3f}); rms_w(a) train {np.sqrt(v):.5f} ho {base_ho:.5f}; frac u_k<0 {float(np.mean(a_t < -1)):.2e}')
lr_d = jnp.asarray(ld('lr'), jnp.float32); sg_d = jnp.asarray(ld('sg')); wd_d = jnp.asarray(ld('words')); DATA = (lr_d, sg_d, wd_d)
a_d = jnp.asarray(a_t, jnp.float32); cdf = jnp.asarray(np.cumsum(Wtr) / Wtr.sum(), jnp.float64)
ho_idx = np.nonzero(ho)[0]; tr_idx = np.nonzero(~ho)[0]
model = S.RatNet8(dt=jnp.float32); theta0, unravel = S.init_flat(model, net_seed); npar = int(theta0.size); th_anchor = theta0 if anchor == 'init' else jnp.zeros_like(theta0)
def d_rows(th, idx, D): lr_, sg_, wd_ = D; return model.apply({'params': unravel(th)}, S.features(lr_[idx], sg_[idx], S.bits_pm(wd_[idx]), jnp.float32))
@jax.jit
def step_fn(th, m, vv, t, key, D, cdf_, a_, lam):
    key, k = jax.random.split(key); idx = jnp.minimum(jnp.searchsorted(cdf_, jax.random.uniform(k, (mb,), jnp.float64)), n - 1)
    def lossf(q): return jnp.mean((d_rows(q, idx, D) - a_[idx]) ** 2) / v + lam * jnp.sum((q - th_anchor) ** 2)
    loss, g = jax.value_and_grad(lossf)(th); gn = jnp.sqrt(jnp.sum(g ** 2)); g = g * jnp.minimum(1.0, clipn / (gn + 1e-12))
    lr_t = lr0 * jnp.where(t < wu, (t + 1) / wu, endf + (1 - endf) * 0.5 * (1 + jnp.cos(jnp.pi * (t - wu) / jnp.maximum(1, steps - wu))))
    m = 0.9 * m + 0.1 * g; vv = 0.999 * vv + 0.001 * g ** 2; mh = m / (1 - 0.9 ** (t + 1)); vh = vv / (1 - 0.999 ** (t + 1))
    return th - lr_t * mh / (jnp.sqrt(vh) + 1e-8), m, vv, key, loss, gn
@jax.jit
def d_chunk(th, idx, D): return d_rows(th, idx, D)
def d_all_rows(th, idx_all, ch=4096):
    out = []
    for i in range(0, len(idx_all), ch):
        q = idx_all[i:i + ch]; k = len(q); q = np.concatenate([q, np.repeat(q[:1], ch - k)]) if k < ch else q
        out.append(np.asarray(d_chunk(th, jnp.asarray(q, jnp.int32), DATA))[:k])
    return np.concatenate(out).astype(np.float64) if out else np.zeros(0)
def ho_rms(th): d = d_all_rows(th, ho_idx); return rmsw(Who[ho_idx], d - a_t[ho_idx])
res_l = {}; secs_all = []
for lam in lams:
    od = f'{OUT}/lam_{lam:g}'; os.makedirs(od, exist_ok=True); theta = theta0; m = jnp.zeros_like(theta); vv = jnp.zeros_like(theta); key = jax.random.PRNGKey(int(sp.get('seed', 1)))
    curve = [(0, ho_rms(theta))]; log(f'HO lam {lam:g} step 0 rms_w_ho {curve[0][1]:.6f} (baseline {base_ho:.6f})'); tl = time.time(); acc = []; secs = []
    for t in range(steps):
        theta, m, vv, key, loss, gn = step_fn(theta, m, vv, jnp.asarray(t, jnp.int32), key, DATA, cdf, a_d, jnp.asarray(lam, jnp.float32)); acc.append(loss)
        if (t + 1) % 100 == 0:
            la = float(np.mean([float(x) for x in acc])); acc = []; dt = (time.time() - tl) / 100; tl = time.time(); secs.append(dt)
            if (t + 1) % 1000 == 0: log(f'PROGRESS lam {lam:g} step {t + 1}/{steps} loss {la:.4e} gnorm {float(gn):.3e} s/step {dt:.4f}')
            if not np.isfinite(la): log('FAILED non-finite loss'); sys.exit(6)
        if (t + 1) % ho_every == 0 or t + 1 == steps:
            r = ho_rms(theta); curve.append((t + 1, r))
    np.save(f'{od}/theta_last.npy', np.asarray(theta, np.float32)); r = curve[-1][1]
    res_l[lam] = dict(rms_w_ho=r, ratio=r / base_ho, dist2=float(jnp.sum((theta - th_anchor) ** 2)), median_s_per_step=float(np.median(secs[1:])) if len(secs) > 1 else None, ho_curve=curve)
    secs_all += secs[1:]; log(f'HO lam {lam:g} final rms_w_ho {r:.6f} ratio {r / base_ho:.4f} ||theta-theta0||^2 {res_l[lam]["dist2"]:.3e}')
best = min(lams, key=lambda l: res_l[l]['rms_w_ho']); thb = jnp.asarray(np.load(f'{OUT}/lam_{best:g}/theta_last.npy')); np.save(f'{OUT}/theta_best.npy', np.asarray(thb, np.float32))
d_all = d_all_rows(thb, np.arange(n)); np.save(f'{OUT}/d_all.npy', d_all.astype(np.float32)); e = d_all - a_t; tk = 1.0 + d_all; uk = 1.0 + a_t
split = lambda W, msk: dict(born_w_t_neg=float(W[msk & (tk < 0)].sum()), born_w_u_neg=float(W[msk & (uk < 0)].sum()), n_t_neg=int((msk & (tk < 0)).sum()), n_u_neg=int((msk & (uk < 0)).sum()),
                            sign_agree_on_u_neg=float(np.mean((tk[msk & (uk < 0)] < 0))) if (msk & (uk < 0)).any() else None)
res = dict(name=name, steps=steps, npar=npar, lams=lams, per_lambda={f'{l:g}': res_l[l] for l in lams}, best_lambda=best, eps_k=res_l[best]['ratio'], rms_w_ho=res_l[best]['rms_w_ho'], rms_w_ho_target=base_ho,
           rms_w_train=rmsw(Wtr, e), ess_train=ess(Wtr), ess_ho=ess(Who), ess_share_train=ess(Wtr) / ess(W0tr), ess_share_ho=ess(Who) / ess(W0ho), alpha_k=K['alpha'], E_k=K['E'],
           train=split(Wtr, ~ho), heldout=split(Who, ho), pool_absd_q9999=float(np.quantile(np.abs(d_all), 0.9999)), pool_absd_max=float(np.max(np.abs(d_all))),
           median_s_per_step=float(np.median(secs_all)) if secs_all else None, wall_s=time.time() - T_WALL, theta_sha256=L3.sha(f'{OUT}/theta_best.npy'), anchor=anchor,
           weights_note='W_k = W_0 |psi_{k-1}/B_0|^2 per split, W_0 = Born of B_0' + (' (FN-mixed / |u_1|)' if sp.get('born_from_c1') else ''), lambda_scale='loss = mse / rms_w(a)^2_train + lambda ||theta - theta_anchor||^2')
json.dump(res, open(f'{OUT}/fit_result.json', 'w'), indent=1, default=float)
log('GATE_S3FIT name=%s best_lambda=%g eps_k=%.4f rms_w_ho=%.6f target_rms_w_ho=%.6f per_lambda_ratio=%s born_w_t_neg_ho=%.3e born_w_u_neg_ho=%.3e pool_absd_q9999=%.4f' % (
    name, best, res['eps_k'], res['rms_w_ho'], base_ho, {f'{l:g}': round(res_l[l]['ratio'], 5) for l in lams}, res['heldout']['born_w_t_neg'], res['heldout']['born_w_u_neg'], res['pool_absd_q9999']))
log(f'COST stage fit wall_s {time.time() - T_WALL:.0f} steps {steps * len(lams)} s_per_step {res["median_s_per_step"]} {L3.device_line()}')
