#!/usr/bin/env python3
"""k5_fit.py OUT_DIR --pool pool_k5.npz --choice choice_k5.json --target T|null0|shuf|brk [--maxit 15]: LM / Gauss-Newton refit of chi(f, b1, b2) = [1 + b1 (H1 - E1) + b2 (H2 - E2)] D_f (2016 + 2 parameters) towards a target on the psi_3 Born pool.
Objective = the round-4 infidelity loss on ratios to psi_3: rows i with r_i = chi(x_i)/psi_3(x_i), t_i = target(x_i)/psi_3(x_i); L = sum (c r - t)^2 / sum t^2 (c by least squares after every step), weights 1 (the rows are Born(psi_3) samples, so this is
||c chi - T||^2 / ||T||^2 over the whole space, importance-sampled by psi_3^2); same LM as ws8lm (Marquardt diagonal with floor 1e-6 max, lambda x5 on rejection, /3 on success, relative-gain stop 3 x < 1e-3), gauge sum r^2 = ... by f -> f c^(1/32).
Held-out = walker groups gid % 20 >= 17.  Targets: T (K4 + a (H - E_T) K4), null0 (K4 itself: the start is exact), shuf (K4 times the step ratio of a RANDOMLY PERMUTED row: same marginal law, no x structure), brk (T with the exchange sign flipped in the step only).
Writes OUT/fit_<target>.npz (f, b1, b2) and OUT/fit_<target>.json (held-out infidelity of the fit and of the start K4 against the target, share, bootstrap errors, ESS, history)."""
import os, sys, json, time, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import k5lib as K5, jax, jax.numpy as jnp
import scipy.linalg as sla
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pool', required=True); ap.add_argument('--choice', required=True); ap.add_argument('--target', default='T'); ap.add_argument('--maxit', type=int, default=15)
ap.add_argument('--nrows', type=int, default=0); ap.add_argument('--chunk', type=int, default=16); ap.add_argument('--seed', type=int, default=17); ap.add_argument('--heldres', default='17,18,19'); ap.add_argument('--suffix', default=''); ap.add_argument('--evalonly', default=''); a_ = ap.parse_args()
os.makedirs(a_.out, exist_ok=True); tag = a_.target; FT = tag + a_.suffix; LOGF = open(f'{a_.out}/fit_{FT}.log', 'a')
def log(m): s = f'{time.strftime("%F %T")} {m}'; print(s, flush=True); LOGF.write(s + '\n'); LOGF.flush()
ch = json.load(open(a_.choice)); P = np.load(a_.pool); R0 = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/'
f0 = np.array(np.load(R0 + 'k4/inputs/psi3_params.npz')['f'], float); f0 = .5 * (f0 + f0.T) * (1 - np.eye(64)); al = ch['alpha']; E1, E2 = ch['E1'], ch['E2']
X = P['X'].astype(np.float64); gid = P['gid']; M = P['m']; psi = P['psi']; k4 = P['k4']
if a_.nrows: ix = np.arange(a_.nrows); X, gid, M, psi, k4 = X[ix], gid[ix], M[ix], psi[ix], k4[ix]; Tfull = P['T'][ix]; Tb = P['Tb'][ix]
else: Tfull = P['T']; Tb = P['Tb']
rng = np.random.default_rng(a_.seed)
if tag == 'T': Tt = Tfull
elif tag == 'brk': Tt = Tb
elif tag == 'null0': Tt = k4
elif tag == 'shuf': rho = Tfull / k4; Tt = k4 * rho[rng.permutation(len(rho))]
else: raise SystemExit('target?')
HR = [int(v) for v in a_.heldres.split(',')]; held = np.isin(gid % 20, HR); tr = np.where(~held)[0]; ho = np.where(held)[0]; tt = Tt / psi; r_k4 = k4 / psi; iu, ju = np.triu_indices(64, 1); lat = K5.PL.lattice(8, 'full')
def infid(t, a): return float(1 - np.sum(t * a) ** 2 / (np.sum(t * t) * np.sum(a * a)))
def groups(idx): u = np.unique(gid[idx]); return [np.where(gid[idx] == q)[0] for q in u]
def boot(idx, fn, nb=100, seed=3):
    grp = groups(idx); rg = np.random.default_rng(seed); out = []
    for _ in range(nb): s = np.concatenate([grp[j] for j in rg.integers(0, len(grp), len(grp))]); out.append(fn(s))
    return np.array(out)
def vals(f, b1, b2, idx): return K5.chi_rows(lat, f, X[idx], M[idx], b1, b2, E1, E2, chunk=64) / psi[idx]
def ls_c(Phi, t): return float(np.sum(t * Phi) / np.sum(Phi * Phi))
x = f0[iu, ju].copy(); b1 = b2 = al; t0 = time.time()
if a_.evalonly:
    z = np.load(a_.evalonly); fz = z['f']; Phz = vals(fz, float(z['b1']), float(z['b2']), ho); np.savez(f'{a_.out}/fit_{FT}_held.npz', Ph=Phz, th=tt[ho], kh=r_k4[ho], gid=gid[ho], held_idx=ho); log(f'evalonly {a_.evalonly}: held I {infid(tt[ho], Phz):.4e} D {infid(tt[ho], r_k4[ho]):.4e}'); sys.exit(0)
def tof(x_): f = np.zeros((64, 64)); f[iu, ju] = x_; f[ju, iu] = x_; return f
Phi = vals(tof(x), b1, b2, tr); chk = np.abs(Phi / r_k4[tr] - 1).max(); log(f'target {tag}: rows {len(X)} train {len(tr)} held {len(ho)}; start chi/K4 - 1 max {chk:.2e}; E1 {E1:.6f} E2 {E2:.6f} alpha {al:.9f} a {ch["a"]:.6f}')
c = ls_c(Phi, tt[tr]); s = c ** (1 / 32.0) if c > 0 else 1.0; x = x * s; Phi = Phi * c; c = 1.0 if c > 0 else c
loss = float(np.sum((c * Phi - tt[tr]) ** 2) / np.sum(tt[tr] ** 2)); lam = 1e-3; hist = [dict(it=0, train_loss=loss, held_I=infid(tt[ho], vals(tof(x), b1, b2, ho)))]; small = 0; it = 0; log(f'it 0 train loss {loss:.5e} held I {hist[0]["held_I"]:.5e}')
nb = 2018
while it < a_.maxit and loss > 1e-14:
    it += 1; ti = time.time(); f = tof(x); JTJ = jnp.zeros((nb, nb)); g = jnp.zeros(nb); r_all = []
    for i, v, J in K5.chi_rows_grad(lat, f, X[tr], M[tr], b1, b2, E1, E2, chunk=a_.chunk):
        k = len(v); sl = slice(i, i + k); pc = jnp.asarray(psi[tr][sl]); Jr = J / pc[:, None]; res = c * (v / pc) - jnp.asarray(tt[tr][sl]); Jc = c * Jr
        JTJ = JTJ + Jc.T @ Jc; g = g + Jc.T @ res
    JTJ = np.asarray(JTJ); g = np.asarray(g); tj = time.time() - ti
    dg = np.maximum(np.diag(JTJ), 1e-6 * np.diag(JTJ).max()); ok = False; ntr = 0
    for rej in range(20):
        Aq = JTJ + lam * np.diag(dg); ntr += 1
        try: step = -sla.solve(Aq, g, assume_a='pos')
        except Exception: step = -np.linalg.lstsq(Aq, g, rcond=None)[0]
        ln = np.inf
        if np.all(np.isfinite(step)):
            xn = x + step[:2016]; b1n = b1 + step[2016]; b2n = b2 + step[2017]; Pn = vals(tof(xn), b1n, b2n, tr)
            if np.all(np.isfinite(Pn)): cn = ls_c(Pn, tt[tr]); ln = float(np.sum((cn * Pn - tt[tr]) ** 2) / np.sum(tt[tr] ** 2))
        if ln < loss: ok = True; break
        lam *= 5.0
    if not ok: log(f'no step lowers the loss (lambda {lam:.1e}); stop'); break
    rel = (loss - ln) / loss; cn = ls_c(Pn, tt[tr]); sc = cn ** (1 / 32.0) if cn > 0 else 1.0; x = xn * sc; b1, b2 = b1n, b2n; c = 1.0 if cn > 0 else cn; Phi = Pn * (cn if cn > 0 else 1.0)
    loss = float(np.sum((c * Phi - tt[tr]) ** 2) / np.sum(tt[tr] ** 2)); lam = max(lam / 3.0, 1e-8); hI = infid(tt[ho], vals(tof(x), b1, b2, ho)); hist.append(dict(it=it, train_loss=loss, held_I=hI, rel_gain=rel, lam=lam, b1=b1, b2=b2, trials=ntr, sec_jac=tj, sec_iter=time.time() - ti))
    log(f'it {it} train loss {loss:.5e} held I {hI:.5e} rel_gain {rel:.2e} lambda {lam:.1e} trials {ntr} b1 {b1:.6f} b2 {b2:.6f} jac {tj:.0f}s iter {time.time() - ti:.0f}s'); small = small + 1 if rel < 1e-3 else 0
    if small >= 3: break
f = tof(x); np.savez(f'{a_.out}/fit_{FT}.npz', f=f, b1=b1, b2=b2, x=x)
Ph = vals(f, b1, b2, ho); th = tt[ho]; kh = r_k4[ho]; np.savez(f'{a_.out}/fit_{FT}_held.npz', Ph=Ph, th=th, kh=kh, gid=gid[ho], held_idx=ho)
I_fit = infid(th, Ph); D = infid(th, kh); share = 1 - I_fit / D if D > 1e-12 else float("nan")
bs = boot(ho, lambda s: 1 - infid(th[s], Ph[s]) / infid(th[s], kh[s])); bI = boot(ho, lambda s: infid(th[s], Ph[s])); bD = boot(ho, lambda s: infid(th[s], kh[s]))
Pt = vals(f, b1, b2, tr); ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum() / len(w))
res = dict(target=tag, suffix=a_.suffix, heldres=HR, rows=int(len(X)), n_train=int(len(tr)), n_held=int(len(ho)), b1=float(b1), b2=float(b2), b1_start=float(al), b2_start=float(al), E1=E1, E2=E2, a=ch['a'], E_T=ch['E_T_used'], I_held_fit=I_fit, I_held_fit_err=float(bI.std()), D_held_start=D, D_held_start_err=float(bD.std()),
           share_held=float(share), share_held_err=float(bs.std()), I_train_fit=infid(tt[tr], Pt), D_train_start=infid(tt[tr], r_k4[tr]), share_train=float(1 - infid(tt[tr], Pt) / infid(tt[tr], r_k4[tr])), c_held=ls_c(Ph, th),
           ess_frac_chi2_over_psi3sq_held=ess(Ph ** 2), ess_frac_T2_held=ess(th ** 2), ess_frac_K4sq_held=ess(kh ** 2), moved_f_rel=float(np.linalg.norm(x - f0[iu, ju] * (x.std() / f0[iu, ju].std() if False else 1)) / np.linalg.norm(f0[iu, ju])),
           iters=it, hist=hist, wall=time.time() - t0)
json.dump(res, open(f'{a_.out}/fit_{FT}.json', 'w'), indent=1, default=float); log(f'DONE {tag}: held I fit {I_fit:.4e} +- {bI.std():.1e}, D(start K4) {D:.4e} +- {bD.std():.1e}, share {share:.3f} +- {bs.std():.3f}, b1 {b1:.5f} b2 {b2:.5f}')
