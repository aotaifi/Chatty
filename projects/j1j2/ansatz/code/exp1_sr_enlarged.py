"""exp1_sr_enlarged.py (experiment 1, ADDITION 2, 12-03): SR-trained control of the ENLARGED class  psi = S(theta_S) x exp(net(spins)),  S = rb8_prod params_01000 (RBM+PP, 6176 real parameters), net = exp1_c0_net.NetModule (float64 here), net head ZERO at init.
The SR step is the one that produced rb8_prod, UNCHANGED: experiments/rbmpp_6x6/rbmpp_train.py (sha256 475c175f..., identical to the copy in rb8_prod/code) -- same Metropolis sampler (sweep of N exchange proposals, f32 acceptance), same O = d log psi/d theta (complex), S = Re cov(O,O),
F = Re cov(O,E_L), d = -lr (S + shift diag S)^-1 F in the diagonally rescaled basis, max_dnorm cap; lr/shift cosine schedule, resume from state.npz.  What changes: the amplitude psi = psi_S exp(net) enters through (i) the sampler's log psi (+ net(sigma)), (ii) E_L(x) = diag + sum_b (J_b/2) [psi_S(y_b)/psi_S(x)] exp(net(y_b) - net(x))
(the fast bond ratios of rbmpp_lib.eloc_full, times the net factor), (iii) the Jacobian over ALL parameters (S's 6176 + the net's).  rbmpp_lib: the repo copy (experiments/rbmpp_6x6/rbmpp_lib.py 0ce17b70) = the rb8_prod production lib (5fa08acc, /scratch/a/A.Otaifi/rbmpp8/scout/h100nvl/code) + the eloc_full refactor (same arithmetic; the diff is 3 hunks, no math).
usage: python exp1_sr_enlarged.py OUT SPEC.json    SPEC keys as rbmpp_train.py plus  init_S (npz, default params_01000.npz), net_theta (npy of the net's flat params, optional), train_S (true: S's parameters are trained too [default]; false: net only), net_ch/net_hid/net_nconv (default 26/64/3 = the placeholder; the SR matrix is P x P float64 with P = 6176 + net params: 20449 -> 3.3 GB x ~4, needs a >= 40 GB card; the smoke on the 4 GB workstation card uses a small net), steps, chains, lr, lr_end, shift, shift_end, max_dnorm, chunk, ckpt_every, seed
       python exp1_sr_enlarged.py OUT SPEC.json --smoke      checks only: (1) with net == 0 the enlarged E_L equals rbmpp_lib's E_L of S on the same configurations (<= 1e-10); BROKEN: one head weight perturbed must change E_L; (2) ONE SR step runs and E at step 0 is printed with its error.
NO production run is staged by this file (the second control arm is in the later budget, not the gate's)."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'experiments', 'rbmpp_6x6'))
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from rbmpp_lib import Lattice, make_fns, make_sampler, random_configs, to32
import exp1_c0_net as C0M

OUT = sys.argv[1]; SPEC = json.load(open(sys.argv[2])); SMOKE = '--smoke' in sys.argv; os.makedirs(OUT, exist_ok=True); T00 = time.time()
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
g = SPEC.get
lat = Lattice(g('L', 8), g('J2', 0.5), g('proj', 'translations')); N = lat.N; NB = lat.NB
BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ); JB = jnp.asarray(lat.JB, jnp.float64)
zS = np.load(g('init_S', '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_01000.npz')); pS = {k: jnp.asarray(zS[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
mod = C0M.NetModule(ch=g('net_ch', 26), hid=g('net_hid', 64), nconv=g('net_nconv', 3), dt=jnp.float64); pnet = mod.init(jax.random.PRNGKey(g('seed', 0)), jnp.zeros((2, N), jnp.float64))['params']
if g('net_theta'):
    _, unr = ravel_pytree(pnet); pnet = unr(jnp.asarray(np.load(g('net_theta')), jnp.float64))
P0 = {'S': pS, 'net': pnet}; flat, unravel = ravel_pytree(P0); P = flat.size
nS = ravel_pytree(pS)[0].size
mask = jnp.concatenate([jnp.full(nS, bool(g('train_S', True))), jnp.ones(P - nS, bool)]) if True else None
# ravel_pytree orders the dict keys alphabetically ('S' < 'net'): the S block comes first
assert list(P0.keys()) == ['S', 'net'] and ravel_pytree(P0)[0][:nS].shape[0] == nS
log(f'lattice {lat.L}x{lat.L} proj {lat.proj} ({lat.nI} images); params {P} = S {nS} + net {P - nS}; train_S {g("train_S", True)}')
fns = make_fns(lat, jnp.float64, True); fns32 = make_fns(lat, jnp.float32, True)
netf = lambda pn, X: mod.apply({'params': pn}, X.astype(jnp.float64).reshape(-1, N))


def eloc_tot(p, s):
    e, lP, rP = fns['eloc_full'](p['S'], s); sf = s.astype(jnp.float64)
    Ys = jax.vmap(lambda k: sf.at[BI[k]].set(sf[BJ[k]]).at[BJ[k]].set(sf[BI[k]]))(jnp.arange(NB))
    nx = netf(p['net'], sf[None])[0]; ny = netf(p['net'], Ys); valid = sf[BI] != sf[BJ]
    off = jnp.sum(jnp.where(valid, 0.5 * JB * rP * jnp.exp(ny - nx), 0.0))
    return fns['diag'](s) + off, lP + nx


def logpsi_tot(p, s): return fns['logpsi'](p['S'], s) + netf(p['net'], s.astype(jnp.float64)[None])[0]
def logpsi_tot32(p, s): return fns32['logpsi'](p['S'], s) + netf(p['net'], s.astype(jnp.float64)[None])[0].astype(jnp.float32)
eloc_v = jax.jit(jax.vmap(eloc_tot, in_axes=(None, 0)))
jac_v = jax.jit(jax.vmap(jax.jacrev(lambda fl, s: jnp.stack([jnp.real(logpsi_tot(unravel(fl), s)), jnp.imag(logpsi_tot(unravel(fl), s))])), in_axes=(None, 0)))
sweep = make_sampler(lat, dict(logpsi=logpsi_tot32))
CH = g('chunk', 128)
def chunks(fn, *args, S):
    outs = [fn(*args, S[i:i + CH]) for i in range(0, S.shape[0], CH)]
    return tuple(jnp.concatenate([o[k] for o in outs]) for k in range(len(outs[0]))) if isinstance(outs[0], tuple) else jnp.concatenate(outs)
def cast32(p): return jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), p)


@jax.jit
def sr_solve(O, El, lr, shift, maxn):                      # rbmpp_train.sr_solve with the enlarged parameter mask
    Om = O - jnp.mean(O, 0); Ec = El - jnp.mean(El); ns = O.shape[0]
    S = jnp.real(Om.conj().T @ Om) / ns; Fv = jnp.real(Om.conj().T @ Ec) / ns
    S = jnp.where(mask[:, None] & mask[None, :], S, 0.0); Fv = jnp.where(mask, Fv, 0.0)
    d = jnp.maximum(jnp.diag(S), 1e-12); sq = jnp.sqrt(d)
    Ss = S / (sq[:, None] * sq[None, :]) + shift * jnp.eye(S.shape[0])
    y = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(Ss), Fv / sq); dl = jnp.where(mask, -lr * y / sq, 0.0)
    nrm = jnp.sqrt(jnp.maximum(dl @ S @ dl, 0.0)); dl = dl * jnp.minimum(1.0, maxn / jnp.maximum(nrm, 1e-30))
    return dl, nrm, jnp.sqrt(jnp.sum(Fv * Fv))


key = jax.random.PRNGKey(1000 + g('seed', 0)); S_ = random_configs(N, g('chains', 256), g('seed', 0)); nsw = g('sweep', N)
for t in range(g('therm', 20)):
    key, k = jax.random.split(key); S_, acc = sweep(cast32(unravel(flat)), S_, k, nsw)
log(f'thermalised, acc {float(acc):.3f}')
if SMOKE:
    # (1) known case: net = 0  =>  E_L equals rbmpp_lib's E_L of S (same configs); broken: one head weight perturbed
    Xk = S_[:32]; e_ref = np.asarray(jax.vmap(fns['eloc'], in_axes=(None, 0))(pS, Xk)[0]); e_tot = np.asarray(eloc_v(unravel(flat), Xk)[0])
    d0 = float(np.abs(e_tot - e_ref).max())
    th = np.asarray(flat).copy(); th[-2] += 0.05; e_b = np.asarray(eloc_v(unravel(jnp.asarray(th)), Xk)[0]); d1 = float(np.abs(e_b - e_ref).max())
    log(f'KNOWN net==0: max |E_L(enlarged) - E_L(S)| = {d0:.2e} (<= 1e-10 required);  BROKEN (one head weight +0.05): max diff {d1:.2e} (must be > 1e-6)')
    # (2) one SR step
    El, lP = chunks(eloc_v, unravel(flat), S=S_); Elr = jnp.real(El); E0 = float(jnp.mean(Elr)) / N; err0 = float(jnp.std(Elr) / np.sqrt(len(Elr))) / N
    J = chunks(jac_v, flat, S=S_); O = J[:, 0, :] + 1j * J[:, 1, :]
    dl, nrm, gn = sr_solve(O, El, g('lr', 0.05), g('shift', 1e-3), g('max_dnorm', 0.3)); flat1 = flat + dl
    El1, _ = chunks(eloc_v, unravel(flat1), S=S_); E1 = float(jnp.mean(jnp.real(El1))) / N
    ok = d0 <= 1e-10 and d1 > 1e-6 and np.isfinite(E0) and float(nrm) > 0 and np.isfinite(E1)
    res = dict(E_step0=E0, err_step0=err0, chains=int(S_.shape[0]), E_after_one_step_same_samples=E1, dnorm=float(nrm), gnorm=float(gn), known_maxdiff=d0, broken_maxdiff=d1, params=int(P), net_params=int(P - nS),
               rb8_prod_E_at_params_01000=-0.49851609496170957, rb8_prod_E_err=9.256009316623873e-05, sec=time.time() - T00)
    res['E_step0_vs_snapshot_sigma'] = (E0 - res['rb8_prod_E_at_params_01000']) / np.hypot(err0, res['rb8_prod_E_err']); res['verdict'] = f'SR_ENLARGED_SMOKE {"PASS" if ok else "FAIL"}'
    json.dump(res, open(f'{OUT}/smoke.json', 'w'), indent=1, default=float); log(json.dumps(res, default=float)); sys.exit(0)
# ------------------------------------------------------------------ production loop (NOT staged): the body of rbmpp_train.py with the enlarged E_L / log psi / Jacobian
steps = g('steps', 1000); lr0, lr1 = g('lr', 0.05), g('lr_end', g('lr', 0.05)); sh0, sh1 = g('shift', 1e-3), g('shift_end', g('shift', 1e-3)); hist = []; STATE = os.path.join(OUT, 'state.npz'); it0 = 0
if g('resume') and os.path.exists(STATE):
    zs = np.load(STATE); flat = jnp.asarray(zs['flat']); S_ = jnp.asarray(zs['S']); key = jnp.asarray(zs['key'], dtype=jnp.uint32); it0 = int(zs['it']); hist.extend([h for h in json.load(open(f'{OUT}/train.json'))['hist'] if h['it'] <= it0]); log(f'RESUMED from {it0}')
for it in range(it0 + 1, steps + 1):
    ts = time.time(); c = 0.5 * (1 - np.cos(np.pi * (it - 1) / max(1, steps - 1))); lr = lr0 + (lr1 - lr0) * c; sh = np.exp(np.log(sh0) + (np.log(sh1) - np.log(sh0)) * c)
    key, k = jax.random.split(key); S_, acc = sweep(cast32(unravel(flat)), S_, k, nsw)
    El, lP = chunks(eloc_v, unravel(flat), S=S_); Elr = jnp.real(El); J = chunks(jac_v, flat, S=S_); O = J[:, 0, :] + 1j * J[:, 1, :]
    dl, nrm, gn = sr_solve(O, El, lr, sh, g('max_dnorm', 0.3)); flat = flat + dl
    E = float(jnp.mean(Elr)); var = float(jnp.var(Elr)); ns = S_.shape[0]
    hist.append(dict(it=it, E=E / N, err=np.sqrt(var / ns) / N, var=var / N, acc=float(acc), dnorm=float(nrm), gnorm=float(gn), lr=lr, shift=sh, t_step=time.time() - ts, wall=time.time() - T00))
    if it % 10 == 0 or it <= 3: log(f'PROGRESS it {it:5d} E/N {E / N:.6f} +- {hist[-1]["err"]:.1e} var/N {hist[-1]["var"]:.3e} acc {float(acc):.2f} |d|_S {float(nrm):.3f} ({hist[-1]["t_step"]:.2f}s)')
    if it % g('ckpt_every', 50) == 0 or it == steps:
        q = unravel(flat); np.savez(f'{OUT}/params_{it:05d}_S.npz', **{k_: np.asarray(v) for k_, v in q['S'].items()}, proj=lat.proj, rbm=True); np.save(f'{OUT}/net_{it:05d}.npy', np.asarray(ravel_pytree(q['net'])[0]))
        json.dump(dict(spec=SPEC, hist=hist), open(f'{OUT}/train.json', 'w'), default=float); np.savez(STATE + '.tmp.npz', flat=np.asarray(flat), S=np.asarray(S_), key=np.asarray(key), it=it); os.replace(STATE + '.tmp.npz', STATE)
    if not np.isfinite(E): log('non-finite energy, stop'); break
log('DONE', time.time() - T00)
