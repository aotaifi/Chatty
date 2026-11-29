#!/usr/bin/env python3
"""standin_fit.py OUTDIR [--shuf] [--nstep N] [--batch B] [--seed S] [--gradcheck-broken] [--gradcheck-only] :
STORAGE_PROBLEM.md 'LEARNED STAND-IN FOR THE WHOLE INNER SUM, 6x6, REGISTERED', arm 1 (real) and its broken version (--shuf).

sigma_0 = s(x): an MLP (36 -> 64 -> 64 -> 1, tanh, the architecture and init of nn_fit_jax.py) on the 36 spins (+-1) of the representative
configuration x ONLY (bit i of the rep code = site i; psi0_6x6_table.npz 'reps', hash 3cd4d301 = the nb tables'). No other input.
Loss, over bond pairs (y, k): y a rep, k one of y's 144 bond columns with nb table >= 0, w = the rep of the flipped configuration:
  L = sum_y w_y sum_k (H_k r_k)^2 [ (s(w) - s(y)) - (la0(w) - la0(y)) ]^2 / sum_y w_y sum_k (H_k r_k)^2
  la0 = ln|chi_0| (x1fit t_R), r_k = exp(la0(w) - la0(y)), H_k = HW_k (bond_split.HW), w_y = n p^2 (cycle6f_store/map0/p_out, the C2 fit's weight).
Sampling: pairs are drawn from the normalised weights (y by its row weight q_y = w_y sum_k (H_k r_k)^2 over the TRAIN reps, then k within the row
with probability (H_k r_k)^2 / sum), so the batch mean of the squared bracket is an unbiased estimate of L.  Each pair takes 2 forward passes.
Holdout: 10% of the reps as rows y (numpy rng 2 permutation, the split of nn_fit_jax.py).  The held-out loss is computed EXACTLY over all held-out
rows and all their bonds (s evaluated on all D reps) every --every steps.
Broken version (--shuf): the bracketed target (la0(w) - la0(y)) of pair (y, k) is replaced by the target of a source pair (y', k') drawn from the SAME
normalised pair weights over all reps by a fixed hash of (y, k) (splitmix64, seed 0x5EED); the weights (H_k r_k)^2 w_y of (y, k) are kept.
  It is a fixed random reassignment with the weighted target marginal kept (a strict permutation of ~1.2e9 pairs would need a 1.2e9-entry table).
Optimiser: Adam (1e-3, 0.9, 0.999, 1e-8), cosine lr 1e-3 -> 1e-6 over NSTEP (nn_fit_jax.py), JAX float64.
EARLY STOP: stop when the held-out weighted loss changes by < 1% over the last 20% of steps, i.e. at an evaluation step t >= 10000 with
  |L_val(t) - L_val(t0)| / L_val(t0) < 0.01, t0 = the evaluation step nearest below 0.8 t.
Gradient check before training: jax gradient vs numpy central finite differences of the numpy loss on 128 fixed pairs, every parameter;
  stop (exit 1, OUTDIR/FAIL_gradcheck) if max rel error > 1e-5.  --gradcheck-broken scales the jax W2 gradient by 1.01 (must fail).
Outputs (no checkpoints): OUTDIR/t_S.npy (s on all reps, max subtracted, float64), params.npz, fit.json (curve, early stop, final exact train/val loss,
eps_rms against the TRUE targets for both arms), steploss.npy."""
import os, sys, json, time, hashlib
import numpy as np
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
sys.path.insert(0, '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code')
import bond_split as BS
A = sys.argv[1:]; OUT = A[0]
def opt(k, d, f=int): return f(A[A.index(k) + 1]) if k in A else d
SHUF = '--shuf' in A; NSTEP = opt('--nstep', 80000); B = opt('--batch', 1 << 16); SEED = opt('--seed', 0); EVERY = opt('--every', 1000)
GCBROKEN = '--gradcheck-broken' in A; GCONLY = '--gradcheck-only' in A; MINSTOP = opt('--minstop', 10000)
os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'; POUT = f'{SC}/cycle6f_store/map0/p_out.npy'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
log(f'standin_fit: jax {jax.__version__} backend {jax.default_backend()} devices {jax.devices()} shuf {SHUF} nstep {NSTEP} batch {B} seed {SEED}')
# ------------------------------------------------------------------ data
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D = len(n); assert D == 15804956
assert md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e' and md5(POUT) == 'be781e279ee733ee85171b1adb53e71d'
la0 = np.load(CHI0).astype(np.float64); p = np.load(POUT).astype(np.float64); wv = n * p * p; assert abs(wv.sum() - 1) < 1e-9
reps = np.load(REPS)['reps']; assert reps.shape == (D,) and hashlib.sha256(np.asarray(reps[::997]).tobytes()).hexdigest()[:16] == '3cd4d30108a54642'
t1 = np.load(f'{BS.TAB}/nb_J1.npy'); t2 = np.load(f'{BS.TAB}/nb_J2.npy'); assert t1.shape == (D, 72) and t2.shape == (D, 72)
log('tables loaded')
perm_ = np.random.default_rng(2).permutation(D); isva = np.zeros(D, bool); isva[perm_[:D // 10]] = True; tr = np.nonzero(~isva)[0]; va = np.nonzero(isva)[0]; del perm_
Dd = dict(la=jnp.asarray(la0), reps=jnp.asarray(reps), t1=jnp.asarray(t1), t2=jnp.asarray(t2), wv=jnp.asarray(wv)); del t1, t2   # device data, passed as an ARGUMENT to every jitted function (never captured)
HW = jnp.asarray(BS.HW); LHW = jnp.log(HW); NS = 36; SH = jnp.arange(NS, dtype=jnp.uint64)
def spins(code): return (((code[:, None] >> SH) & jnp.uint64(1)).astype(jnp.float64) * 2.0 - 1.0)
def rowinfo(Dd, y):
    """neighbour reps (R,144), valid mask, log of the within-row pair weight ln (H_k r_k)^2 (-inf where invalid)"""
    tb = jnp.concatenate([Dd['t1'][y], Dd['t2'][y]], 1); vb = tb >= 0; tt = jnp.where(vb, tb, 0)
    lq = jnp.where(vb, 2.0 * (LHW[None, :] + Dd['la'][tt] - Dd['la'][y][:, None]), -jnp.inf); return tt, vb, lq
@jax.jit
def _rowq(Dd, y):
    tt, vb, lq = rowinfo(Dd, y); m = jnp.max(lq, 1); m = jnp.where(jnp.isfinite(m), m, 0.0); return Dd['wv'][y] * jnp.exp(m) * jnp.exp(lq - m[:, None]).sum(1)
q = np.concatenate([np.asarray(_rowq(Dd, jnp.asarray(np.arange(i, min(D, i + (1 << 18)))))) for i in range(0, D, 1 << 18)]); assert np.isfinite(q).all() and (q >= 0).all()
log(f'row weights q: sum {q.sum():.6e} train share {q[tr].sum() / q.sum():.4f}')
Dd.update(cdf_tr=jnp.asarray(np.cumsum(q[tr])), cdf_all=jnp.asarray(np.cumsum(q)), tr=jnp.asarray(tr)); NTR = len(tr)
def pick_k(lq, u):
    """inverse-cdf draw of the bond column within each row with probability exp(lq) / sum (deterministic in u)"""
    m = jnp.max(lq, 1, keepdims=True); c = jnp.cumsum(jnp.exp(lq - m), 1); k = jax.vmap(jnp.searchsorted)(c, u * c[:, -1])
    return jnp.minimum(k, 143)
M53 = 2.0 ** -53
def splitmix(x):
    x = x + jnp.uint64(0x9E3779B97F4A7C15); x = (x ^ (x >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB); return x ^ (x >> jnp.uint64(31))
def shuf_target(Dd, y, k):
    """target of the source pair of (y, k): y' by row weight over all reps, k' within y'; both from a fixed hash of (y, k)"""
    h1 = splitmix(y.astype(jnp.uint64) * jnp.uint64(144) + k.astype(jnp.uint64) + jnp.uint64(0x5EED)); h2 = splitmix(h1)
    u1 = (h1 >> jnp.uint64(11)).astype(jnp.float64) * M53; u2 = (h2 >> jnp.uint64(11)).astype(jnp.float64) * M53
    y2 = jnp.minimum(jnp.searchsorted(Dd['cdf_all'], u1 * Dd['cdf_all'][-1]), D - 1); tt, vb, lq = rowinfo(Dd, y2); k2 = pick_k(lq, u2)
    w2 = jnp.take_along_axis(tt, k2[:, None], 1)[:, 0]; return Dd['la'][w2] - Dd['la'][y2]
def draw(Dd, key):
    """B pairs from the normalised train pair weights: spins of y and w, and the (true or shuffled) target"""
    k1, k2 = jax.random.split(key); u1 = jax.random.uniform(k1, (B,), jnp.float64); u2 = jax.random.uniform(k2, (B,), jnp.float64)
    y = Dd['tr'][jnp.minimum(jnp.searchsorted(Dd['cdf_tr'], u1 * Dd['cdf_tr'][-1]), NTR - 1)]; tt, vb, lq = rowinfo(Dd, y); k = pick_k(lq, u2)
    w = jnp.take_along_axis(tt, k[:, None], 1)[:, 0]; tgt = shuf_target(Dd, y, k) if SHUF else Dd['la'][w] - Dd['la'][y]
    return spins(Dd['reps'][y]), spins(Dd['reps'][w]), tgt
# ------------------------------------------------------------------ the MLP (nn_fit_jax.py's, NIN = 36), numpy twin for the finite differences
H = 64; NIN = NS; KEYS = ('W1', 'b1', 'W2', 'b2', 'w3', 'b3'); rng = np.random.default_rng(SEED)
P = dict(W1=rng.normal(0, 1 / np.sqrt(NIN), (NIN, H)), b1=np.zeros(H), W2=rng.normal(0, 1 / np.sqrt(H), (H, H)), b2=np.zeros(H), w3=rng.normal(0, 1 / np.sqrt(H), H), b3=np.zeros(()))
NPAR = sum(np.size(P[k]) for k in KEYS); log(f'MLP 36-64-64-1 tanh, parameters {NPAR}')
def nfwd(P, z): return np.tanh(np.tanh(z @ P['W1'] + P['b1']) @ P['W2'] + P['b2']) @ P['w3'] + P['b3']
def nloss(P, zy, zw, t): r = nfwd(P, zw) - nfwd(P, zy) - t; return float((r * r).mean())
def jfwd(P, z): return jnp.tanh(jnp.tanh(z @ P['W1'] + P['b1']) @ P['W2'] + P['b2']) @ P['w3'] + P['b3']
def jloss(P, zy, zw, t): r = jfwd(P, zw) - jfwd(P, zy) - t; return (r * r).mean()
jvg = jax.jit(jax.value_and_grad(jloss))
# gradient check (pairs from the real draw, key 1)
zy, zw, tg = (np.asarray(a)[:128] for a in jax.jit(draw)(Dd, jax.random.PRNGKey(1)))
_, Gj = jvg({k: jnp.asarray(P[k]) for k in KEYS}, jnp.asarray(zy), jnp.asarray(zw), jnp.asarray(tg)); G = {k: np.asarray(Gj[k]) for k in KEYS}
if GCBROKEN: G['W2'] = G['W2'] * 1.01
gmax = max(np.abs(np.atleast_1d(G[k])).max() for k in KEYS); mx = mxa = 0.0; e = 1e-6
for kk in KEYS:
    a = np.atleast_1d(P[kk]).astype(np.float64).copy(); ga = np.atleast_1d(G[kk])
    for j in np.ndindex(a.shape):
        o = a[j]; a[j] = o + e; Lp = nloss({**P, kk: a.reshape(np.shape(P[kk]))}, zy, zw, tg); a[j] = o - e; Lm = nloss({**P, kk: a.reshape(np.shape(P[kk]))}, zy, zw, tg); a[j] = o
        fd = (Lp - Lm) / (2 * e); mxa = max(mxa, abs(fd - ga[j])); mx = max(mx, abs(fd - ga[j]) / max(abs(fd), abs(ga[j]), 1e-3 * gmax))
log(f'GRADCHECK max rel error {mx:.3e} (denominator max(|fd|,|g|,1e-3*max|g|)); max abs error {mxa:.3e}; max|g| {gmax:.3e}; {NPAR} parameters, 128 pairs{" [BROKEN: W2 grad x1.01]" if GCBROKEN else ""}')
GC = mx
if mx > 1e-5: open(f'{OUT}/FAIL_gradcheck', 'w').write(str(mx)); log('VERDICT_SI_FIT FAILED gradcheck'); sys.exit(1)
if GCONLY: log('gradcheck only: done'); sys.exit(0)
# ------------------------------------------------------------------ exact losses over all bonds of a row set
@jax.jit
def _s_chunk(Dd, P, i): return jfwd(P, spins(Dd['reps'][i]))
def s_all(P):
    return jnp.concatenate([_s_chunk(Dd, P, jnp.arange(i, min(D, i + (1 << 20)))) for i in range(0, D, 1 << 20)])
from functools import partial
@partial(jax.jit, static_argnums=3)
def _pair_chunk(Dd, sv, y, shuf):
    tt, vb, lq = rowinfo(Dd, y); wq = jnp.where(vb, Dd['wv'][y][:, None] * jnp.exp(lq), 0.0); true_t = Dd['la'][tt] - Dd['la'][y][:, None]
    if shuf:
        R = y.shape[0]; yy = jnp.repeat(y, 144); kk = jnp.tile(jnp.arange(144), R); tg = shuf_target(Dd, yy, kk).reshape(R, 144)
    else: tg = true_t
    ds = sv[tt] - sv[y][:, None]; return (wq * (ds - tg) ** 2).sum(), (wq * (ds - true_t) ** 2).sum(), wq.sum()
@jax.jit
def _pair_chunk_pre(Dd, sv, y, tg):
    tt, vb, lq = rowinfo(Dd, y); wq = jnp.where(vb, Dd['wv'][y][:, None] * jnp.exp(lq), 0.0); true_t = Dd['la'][tt] - Dd['la'][y][:, None]
    ds = sv[tt] - sv[y][:, None]; return (wq * (ds - tg) ** 2).sum(), (wq * (ds - true_t) ** 2).sum(), wq.sum()
@jax.jit
def _shuf_rows(Dd, y):
    R = y.shape[0]; return shuf_target(Dd, jnp.repeat(y, 144), jnp.tile(jnp.arange(144), R)).reshape(R, 144)
VPRE = None
if SHUF:   # the held-out rows' shuffled targets, computed once (1.6e6 x 144 float64 = 1.8 GB on the device) so each held-out evaluation is as fast as the real arm's
    tv = time.time(); VPRE = jnp.concatenate([_shuf_rows(Dd, jnp.asarray(va[i:i + 2048])) for i in range(0, len(va), 2048)]); log(f'held-out shuffled targets precomputed {VPRE.shape} in {time.time() - tv:.1f}s')
def exact(sv, rows, shuf=SHUF, ch=None, pre=None):
    ch = ch or (1 << 11 if shuf else 1 << 15); a = b = c = 0.0
    if pre is not None: ch = 1 << 15
    for i in range(0, len(rows), ch):
        if pre is not None: x, y_, z = _pair_chunk_pre(Dd, sv, jnp.asarray(rows[i:i + ch]), pre[i:i + ch])
        else: x, y_, z = _pair_chunk(Dd, sv, jnp.asarray(rows[i:i + ch]), shuf)
        a += float(x); b += float(y_); c += float(z)
    return a / c, b / c        # (loss on the fit's targets, loss on the true targets = eps_rms^2)
# ------------------------------------------------------------------ Adam, cosine, scan segments
b1_, b2_, ea = 0.9, 0.999, 1e-8
@jax.jit
def _segment(Dd, P, m, v, key, lrs, bc1s, bc2s):
    def _step(carry, x):
        P, m, v, key = carry; lr, bc1, bc2 = x; key, sk = jax.random.split(key); zy, zw, t = draw(Dd, sk); L, G = jax.value_and_grad(jloss)(P, zy, zw, t)
        m = {k: b1_ * m[k] + (1 - b1_) * G[k] for k in KEYS}; v = {k: b2_ * v[k] + (1 - b2_) * G[k] ** 2 for k in KEYS}
        P = {k: P[k] - lr * (m[k] / bc1) / (jnp.sqrt(v[k] / bc2) + ea) for k in KEYS}; return (P, m, v, key), L
    (P, m, v, key), Ls = jax.lax.scan(_step, (P, m, v, key), (lrs, bc1s, bc2s)); return P, m, v, key, Ls
Pd = {k: jnp.asarray(np.asarray(P[k], np.float64)) for k in KEYS}; md = {k: jnp.zeros_like(Pd[k]) for k in KEYS}; vd = {k: jnp.zeros_like(Pd[k]) for k in KEYS}
key = jax.random.PRNGKey(1000 + SEED); allL = np.full(NSTEP, np.nan); curve = []; hist = {}; stop = None; SEG = 500; tst = time.time()
for a in range(1, NSTEP + 1, SEG):
    b = min(a + SEG - 1, NSTEP); st = np.arange(a, b + 1)
    lrs = 1e-6 + 0.5 * (1e-3 - 1e-6) * (1 + np.cos(np.pi * (st - 1) / NSTEP)); bc1s = 1 - b1_ ** st; bc2s = 1 - b2_ ** st
    Pd, md, vd, key, Ls = _segment(Dd, Pd, md, vd, key, jnp.asarray(lrs), jnp.asarray(bc1s), jnp.asarray(bc2s)); Ls = np.asarray(Ls); allL[a - 1:b] = Ls
    if not np.isfinite(Ls).all(): log('VERDICT_SI_FIT FAILED nonfinite batch loss'); sys.exit(3)
    if a == 1: log(f'TIMING first {b} steps in {time.time() - tst:.1f}s (incl. compile)')
    if b == 2 * SEG: log(f'TIMING steps {SEG + 1}-{b} in {time.time() - t2s:.1f}s ({(time.time() - t2s) / SEG:.4f} s/step, compiled)')
    if a == 1: t2s = time.time()
    if b % EVERY == 0 or b == NSTEP:
        te = time.time(); sv = s_all(Pd); lv, lvt = exact(sv, va, pre=VPRE); hist[b] = lv
        if SHUF and len(hist) == 1: lv2, _ = exact(sv, va); log(f'PRECHECK held-out loss precomputed {lv:.10e} vs on-the-fly {lv2:.10e} rel {abs(lv - lv2) / lv2:.2e}'); assert abs(lv - lv2) <= 1e-9 * lv2
        curve.append(dict(step=b, train_batch=float(Ls.mean()), val=lv, val_true=lvt, lr=float(lrs[-1]))); log(f'step {b} train(batch mean) {Ls.mean():.5e} val(exact, held-out) {lv:.5e} eps_rms_val(true targets) {np.sqrt(lvt):.5f} lr {lrs[-1]:.3e} eval {time.time() - te:.1f}s')
        if b >= MINSTOP:
            t0 = max(s_ for s_ in hist if s_ <= 0.8 * b); ch = abs(lv - hist[t0]) / hist[t0]
            if ch < 0.01: stop = dict(step=b, ref_step=t0, rel_change=ch); log(f'EARLYSTOP at step {b}: |L_val({b}) - L_val({t0})| / L_val({t0}) = {ch:.4f} < 0.01'); break
# ------------------------------------------------------------------ outputs
sv = s_all(Pd); ltr, ltrt = exact(sv, tr); lv, lvt = exact(sv, va, pre=VPRE); s_np = np.asarray(sv); assert np.isfinite(s_np).all()
log(f'FINAL exact loss train {ltr:.5e} val {lv:.5e}; eps_rms (true targets) train {np.sqrt(ltrt):.5f} val {np.sqrt(lvt):.5f}; steps run {b}')
np.save(f'{OUT}/t_S.npy', s_np - s_np.max()); np.savez(f'{OUT}/params.npz', **{k: np.asarray(Pd[k]) for k in KEYS}); np.save(f'{OUT}/steploss.npy', allL[:b])
json.dump(dict(shuf=SHUF, nstep=NSTEP, steps_run=b, batch=B, seed=SEED, nparam=NPAR, grad_check_max_rel=GC, early_stop=stop, final_train_loss=ltr, final_val_loss=lv,
               eps_rms_true_train=float(np.sqrt(ltrt)), eps_rms_true_val=float(np.sqrt(lvt)), curve=curve, t_S_md5=md5(f'{OUT}/t_S.npy'), sec=time.time() - T0,
               engine=dict(script=os.path.abspath(__file__), jax=jax.__version__, backend=jax.default_backend(), devices=[str(d) for d in jax.devices()])), open(f'{OUT}/fit.json', 'w'), indent=1)
log(f'VERDICT_SI_FIT DONE {"shuf" if SHUF else "real"} steps {b} t_S md5 {md5(f"{OUT}/t_S.npy")}')
