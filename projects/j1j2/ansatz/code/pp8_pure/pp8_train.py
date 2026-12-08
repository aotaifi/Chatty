"""pp8_train.py: rb8_prod's trainer (experiments/rbmpp_6x6/rbmpp_train.py, sha256 475c175f, = Paderborn rb8_prod/code) with an IN-RUN PLATEAU
STOPPING RULE added (PI task 2026-12-08 18:06, pure pair product at 8x8; run dir runs/j1j2/pp8_pure).  rbmpp_lib.py beside it = rb8_prod's lib (sha256 5fa08acc).
Pure pair product: spec rbm false, proj 'none' (one image, no spin flip, no translation sum): psi = eps det f[U, D], f real full N x N
(the lib has no translation-invariant f parametrisation, so the state is NOT exactly translation-invariant).
Plateau rule (spec 'plateau': {W, every, min_steps, tol, nsig, nconsec, anneal}): every `every` steps after min_steps, d = mean E/N over steps
(it-2W, it-W] minus mean over (it-W, it]; sigma_d from 20-step block means of both windows; the check passes if d < max(tol, nsig sigma_d).
After nconsec passes in a row (at step t_p) the schedule leaves the cosine and anneals log-linearly from (lr(t_p), shift(t_p)) to
(lr_end, shift_end) in `anneal` steps, then stops: STOP_REASON plateau.  Without a trigger the cosine runs to 'steps': STOP_REASON max_steps.
Every check prints a PLATEAU_CHECK line; the last log line before DONE is 'STOP_REASON ...'.
Translation-invariant pairing (spec 'pairing': 'tinv', 'bc': [bx, by]; pp8_tinv.py): f = A theta, SR over theta (31 parameters at L 8 with one
antiperiodic direction); the npz keeps the full f so pp2_lemma / the grader / the targets are unchanged.
Original docstring follows.
SR (stochastic reconfiguration = natural gradient / imaginary-time projection) optimisation of RBM+PP by VMC.

  python rbmpp_train.py OUT SPEC.json
SPEC keys (defaults in brackets):
  L [6], J2 [0.5], proj ['simple'], M [16], rbm [true], seed [0], init [null: npz of params to start from;
  'rbm_from_pp': true adds a fresh small random RBM to an init without one], steps [2000], chains [2048],
  sweep [N proposals per chain between samples], therm [20 sweeps], lr [0.03] (lr_end, cosine), shift [1e-3]
  (relative diagonal shift of the rescaled S, shift_end), max_dnorm [0.2] (cap on sqrt(d^T S d)), chunk [256],
  ckpt_every [50], eval_samples [0: final high-statistics VMC energy with blocking], eval_proj [list],
  resume [false: continue from OUT/state.npz (params, chain configurations, RNG key, step) written at every
  checkpoint; the lr/shift schedule is a function of the step, so a resumed run follows the same schedule].
Every step records E/N, its naive error, Var(E_loc)/N, acceptance, |d|_S, wall-clock. Parameters are saved
every ckpt_every steps (params_XXXXX.npz, ~40 kB each) so that intermediate (moderate) checkpoints can be used.
SR: theta real (f, Re b, Im b, Re W, Im W); O = d log psi_P / d theta (complex);
  S = Re cov(O, O), F = Re cov(O, E_loc);  d = -lr (S + shift diag S)^-1 F (solved in the diagonally rescaled
  basis by Cholesky).
"""
import json, os, sys, time
import numpy as np
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from rbmpp_lib import Lattice, init_params, make_fns, make_sampler, random_configs, to32
jax.config.update("jax_enable_x64", True)

OUT = sys.argv[1]; SPEC = json.load(open(sys.argv[2])); os.makedirs(OUT, exist_ok=True)
T00 = time.time()


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


g = SPEC.get
lat = Lattice(g('L', 6), g('J2', 0.5), g('proj', 'simple'))
N = lat.N
use_rbm = g('rbm', True)
p = init_params(lat, M=g('M', 16), seed=g('seed', 0), rbm=use_rbm)
if g('init'):
    z = np.load(g('init'))
    for k in z.files:
        if k in p: p[k] = jnp.asarray(z[k])
    if g('rbm_from_pp'):
        q = init_params(lat, M=g('M', 16), seed=g('seed', 0) + 100, rbm=True)
        for k in ('bre', 'bim', 'Wre', 'Wim'): p[k] = q[k]
if not use_rbm:
    for k in ('bre', 'bim', 'Wre', 'Wim'): p[k] = jnp.zeros_like(p[k])
if use_rbm:
    flat, unravel = ravel_pytree(p)
    P = flat.size
    # active-parameter mask built on the pytree (ravel_pytree orders keys alphabetically: Wim, Wre, bim, bre, f)
    mask = ravel_pytree({k: jnp.full(v.shape, (k == 'f') or use_rbm) for k, v in p.items()})[0] > 0.5
elif g('pairing', 'full') == 'tinv':
    # pp8 main arm (FN-lead 12-08): translation-invariant singlet pairing f = A theta (pp8_tinv.build, BC spec 'bc' = [bx, by]); SR vector = theta,
    # the gradient goes through the linear map by autodiff (jacrev of logpsi(unravel(theta))).  The npz stores the full f = A theta (+ theta, disp, bc).
    import pp8_tinv
    BC = tuple(int(b) for b in g('bc', [1, -1])); A_np, DISP = pp8_tinv.build(lat.L, BC); A_t = jnp.asarray(A_np)
    _Z = {k: jnp.zeros_like(p[k]) for k in ('bre', 'bim', 'Wre', 'Wim')}
    rng_t = np.random.default_rng(g('seed', 0)); Rd = np.sqrt(np.minimum(DISP, lat.L - DISP).astype(float) ** 2 @ np.ones(2))
    flat = jnp.asarray(rng_t.uniform(-1, 1, A_np.shape[1]) * 0.5 * Rd ** -2.0)          # published init law fmax ~ R^-2, on the representatives
    if g('init'):
        zi = np.load(g('init')); flat = jnp.asarray(zi['g_theta']) if 'g_theta' in zi.files else jnp.asarray(np.linalg.lstsq(A_np, zi['f'].ravel(), rcond=None)[0])
    unravel = lambda fl: dict(f=(A_t @ fl).reshape(N, N), **_Z)
    P = flat.size; mask = jnp.ones(P, bool)
else:
    # pp8 change (cost only, same SR step): with rbm off the SR vector is f alone (N*N), not f + the zeroed RBM block
    # (the original masks the RBM rows of S to zero, which decouples them; the f block of the solve is the same).
    _Z = {k: jnp.zeros_like(p[k]) for k in ('bre', 'bim', 'Wre', 'Wim')}
    flat = jnp.asarray(p['f']).ravel()
    unravel = lambda fl: dict(f=fl.reshape(N, N), **_Z)
    P = flat.size; mask = jnp.ones(P, bool)
assert int(mask.sum()) == (P if (use_rbm or g('pairing', 'full') == 'tinv') else N * N)
log(f'lattice {lat.L}x{lat.L} proj {lat.proj} ({lat.nI} images) rbm {use_rbm} params {P} (active {int(mask.sum())})')

fns = make_fns(lat, jnp.float64, use_rbm)
SDT = jnp.float64 if g('sampler_dtype', 'float32') == 'float64' else jnp.float32
sweep = make_sampler(lat, make_fns(lat, SDT, use_rbm))
cast = (lambda q: q) if SDT == jnp.float64 else to32
CH = g('chunk', 256)
eloc_v = jax.jit(jax.vmap(fns['eloc'], in_axes=(None, 0)))
jac_v = jax.jit(jax.vmap(jax.jacrev(lambda fl, s: fns['logpsi_ri'](unravel(fl), s)), in_axes=(None, 0)))


def chunks(fn, *args, S):
    outs = [fn(*args, S[i:i + CH]) for i in range(0, S.shape[0], CH)]
    if isinstance(outs[0], tuple):
        return tuple(jnp.concatenate([o[k] for o in outs]) for k in range(len(outs[0])))
    return jnp.concatenate(outs)


@jax.jit
def sr_solve(O, El, lr, shift, maxn):
    Om = O - jnp.mean(O, 0)
    Ec = El - jnp.mean(El)
    ns = O.shape[0]
    S = jnp.real(Om.conj().T @ Om) / ns
    F = jnp.real(Om.conj().T @ Ec) / ns
    S = jnp.where(mask[:, None] & mask[None, :], S, 0.0); F = jnp.where(mask, F, 0.0)
    d = jnp.maximum(jnp.diag(S), 1e-12)
    sq = jnp.sqrt(d)
    Ss = S / (sq[:, None] * sq[None, :]) + shift * jnp.eye(S.shape[0])
    y = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(Ss), F / sq)
    dl = -lr * y / sq
    dl = jnp.where(mask, dl, 0.0)
    nrm = jnp.sqrt(jnp.maximum(dl @ S @ dl, 0.0))
    dl = dl * jnp.minimum(1.0, maxn / jnp.maximum(nrm, 1e-30))
    return dl, nrm, jnp.sqrt(jnp.sum(F * F))


def save(tag, fl):
    q = unravel(fl)
    extra = dict(g_theta=np.asarray(fl), g_disp=DISP, bc=np.array(BC), pairing='tinv') if g('pairing', 'full') == 'tinv' else {}
    np.savez(os.path.join(OUT, f'params_{tag}.npz'), **{k: np.asarray(v) for k, v in q.items()},
             proj=lat.proj, rbm=use_rbm, **extra)


key = jax.random.PRNGKey(1000 + g('seed', 0))
S = random_configs(N, g('chains', 2048), g('seed', 0))
nsw = g('sweep', N)
t0 = time.time()
acc = jnp.nan
_resuming = bool(g('resume')) and os.path.exists(os.path.join(OUT, 'state.npz'))
for t in range(0 if _resuming else g('therm', 20)):
    key, k = jax.random.split(key)
    S, acc = sweep(cast(unravel(flat)), S, k, nsw)
log(f'thermalised ({time.time() - t0:.0f}s), acc {float(acc):.3f}')

steps = g('steps', 2000)
lr0, lr1 = g('lr', 0.03), g('lr_end', g('lr', 0.03))
sh0, sh1 = g('shift', 1e-3), g('shift_end', g('shift', 1e-3))
hist = []
F = os.path.join(OUT, 'train.json')
res = dict(spec=SPEC, nparams=int(P), nactive=int(mask.sum()), images=lat.nI, hist=hist)
STATE = os.path.join(OUT, 'state.npz')
it0 = 0
PL = dict(W=200, every=100, min_steps=600, tol=1e-5, nsig=2.0, nconsec=2, anneal=300); PL.update(g('plateau') or {})
tp = -1; npass = 0; stop_reason = 'max_steps'; lr_tp = sh_tp = None
if g('resume') and os.path.exists(STATE):
    zs = np.load(STATE)
    flat = jnp.asarray(zs['flat']); S = jnp.asarray(zs['S']); key = jnp.asarray(zs['key'], dtype=jnp.uint32); it0 = int(zs['it'])
    tp = int(zs['tp']) if 'tp' in zs.files else -1; npass = int(zs['npass']) if 'npass' in zs.files else 0
    hist.extend([h for h in json.load(open(F))['hist'] if h['it'] <= it0])
    assert len(hist) == it0, (len(hist), it0)
    log(f'RESUMED from step {it0} (state.npz)')
else:
    save('00000', flat)


def save_state(it):
    tmp = os.path.join(OUT, 'state_tmp.npz')
    np.savez(tmp, flat=np.asarray(flat), S=np.asarray(S), key=np.asarray(key), it=it, tp=tp, npass=npass)
    os.replace(tmp, STATE)


def sched(i):
    c = 0.5 * (1 - np.cos(np.pi * (i - 1) / max(1, steps - 1)))
    return lr0 + (lr1 - lr0) * c, np.exp(np.log(sh0) + (np.log(sh1) - np.log(sh0)) * c)


def plateau_check(it):
    W = int(PL['W']); E = np.array([h['E'] for h in hist[it - 2 * W:it]])
    a, b = E[:W], E[W:]; nb = max(2, W // 20)
    ba = a[:nb * (W // nb)].reshape(nb, -1).mean(1); bb = b[:nb * (W // nb)].reshape(nb, -1).mean(1)
    sd = np.sqrt(ba.var(ddof=1) / nb + bb.var(ddof=1) / nb); d = a.mean() - b.mean()
    return d, sd, d < max(PL['tol'], PL['nsig'] * sd)


for it in range(it0 + 1, steps + 1):
    ts = time.time()
    if tp < 0:
        lr, sh = sched(it)
    else:
        lt, st = sched(tp); x = min(1.0, (it - tp) / max(1, PL['anneal']))
        lr = float(np.exp(np.log(lt) + (np.log(lr1) - np.log(lt)) * x)); sh = float(np.exp(np.log(st) + (np.log(sh1) - np.log(st)) * x))
    key, k = jax.random.split(key)
    S, acc = sweep(cast(unravel(flat)), S, k, nsw)
    tsm = time.time() - ts
    El, lP = chunks(eloc_v, unravel(flat), S=S)
    Elr = jnp.real(El)
    J = chunks(jac_v, flat, S=S)                          # (ns, 2, P)
    O = J[:, 0, :] + 1j * J[:, 1, :]
    dl, nrm, gn = sr_solve(O, El, lr, sh, g('max_dnorm', 0.2))
    flat = flat + dl
    E = float(jnp.mean(Elr)); var = float(jnp.var(Elr)); ns = S.shape[0]
    rec = dict(it=it, E=E / N, err=np.sqrt(var / ns) / N, var=var / N, Eim=float(jnp.mean(jnp.imag(El))) / N,
               acc=float(acc), dnorm=float(nrm), gnorm=float(gn), lr=lr, shift=sh, t_step=time.time() - ts,
               t_sample=tsm, wall=time.time() - T00)
    hist.append(rec)
    if it % 10 == 0 or it <= 3:
        log(f'PROGRESS it {it:5d} E/N {E / N:.6f} +- {rec["err"]:.1e} var/N {rec["var"]:.3e} acc {rec["acc"]:.2f} '
            f'|d|_S {rec["dnorm"]:.3f} |F| {rec["gnorm"]:.2e} ({rec["t_step"]:.2f}s, sample {tsm:.2f}s)')
    if it % g('ckpt_every', 50) == 0 or it == steps:
        save(f'{it:05d}', flat); json.dump(res, open(F, 'w'), default=float); save_state(it)
    if not np.isfinite(E):
        log('non-finite energy, stop'); stop_reason = 'non_finite'; break
    if tp < 0 and it >= max(PL['min_steps'], 2 * PL['W']) and it % PL['every'] == 0:
        d, sd, ok = plateau_check(it); npass = npass + 1 if ok else 0
        log(f'PLATEAU_CHECK it {it} drop/N {d:.3e} sigma {sd:.2e} tol {PL["tol"]:.1e} pass {ok} consec {npass}')
        if npass >= PL['nconsec']:
            tp = it; log(f'PLATEAU reached at it {it}: annealing {PL["anneal"]} steps to lr {lr1} shift {sh1}')
    if tp >= 0 and it >= tp + PL['anneal']:
        stop_reason = f'plateau (trigger it {tp}, anneal {PL["anneal"]} steps, stopped it {it})'
        save(f'{it:05d}', flat); json.dump(res, open(F, 'w'), default=float); save_state(it); break
    if g('stop_at') and it >= g('stop_at'):                # same schedule as a 'steps' run, stopped early
        save(f'{it:05d}', flat); save_state(it); log('stop_at reached'); stop_reason = 'stop_at'; break
save('final', flat)
res['stop_reason'] = stop_reason; res['plateau_trigger'] = tp; res['steps_done'] = len(hist); res['plateau_rule'] = PL
log(f'STOP_REASON {stop_reason} steps_done {len(hist)}')
res['train_sec'] = time.time() - T00
json.dump(res, open(F, 'w'), default=float)


# ---------------------------------------------------------------- final high-statistics VMC energy (blocking)
def vmc_energy(fl, proj, nsamp, key, S0):
    lat.set_proj(proj)
    f64 = make_fns(lat, jnp.float64, use_rbm); f32 = make_fns(lat, jnp.float32, use_rbm)
    ev = jax.jit(jax.vmap(f64['eloc'], in_axes=(None, 0))); sw = make_sampler(lat, f32)
    pp = unravel(fl); p32 = to32(pp); Sx = S0
    for _ in range(g('therm', 20)):
        key, k = jax.random.split(key); Sx, _ = sw(p32, Sx, k, nsw)
    means = []
    while len(means) * Sx.shape[0] < nsamp:
        key, k = jax.random.split(key); Sx, _ = sw(p32, Sx, k, nsw)
        El = jnp.concatenate([ev(pp, Sx[i:i + CH])[0] for i in range(0, Sx.shape[0], CH)])
        means.append(np.asarray(jnp.real(El)))
    A = np.array(means)                                    # (sweeps, chains)
    m = A.mean()
    chain_means = A.mean(0)                                # chains are independent: error from chain means
    err = chain_means.std(ddof=1) / np.sqrt(A.shape[1])
    return dict(proj=proj, E=m / N, err=err / N, var=float(A.var()) / N, nsamp=int(A.size), sweeps=A.shape[0])


if g('eval_samples', 0):
    res['eval'] = []
    for proj in g('eval_proj', [lat.proj]):
        te = time.time()
        r = vmc_energy(flat, proj, g('eval_samples'), jax.random.PRNGKey(77), S)
        r['sec'] = time.time() - te; res['eval'].append(r); log('eval', r)
        json.dump(res, open(F, 'w'), default=float)
res['sec'] = time.time() - T00
json.dump(res, open(F, 'w'), default=float)
log('DONE', res['sec'])
