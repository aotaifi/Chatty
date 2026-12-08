"""ppsum46_fit.py: fit psi = sum_t c_t P[psi_{f_t}] (free full 24x24 pairings f_t, P = projector onto the ground state's sector) to a target
given in sector coordinates (ppsum46_lib.Sector), exact on the full sector.  Port of ppsum_fit.py (4x4):
loss = || Phi c - t ||^2 / ||t||^2 with the optimal c from exact least squares at every step (variable projection), phi_t = u_t / |u_t|,
u_t = P psi_{f_t}; L-BFGS-B over all f_t; gradient by the envelope theorem (r orthogonal to every phi_t: dL/du_t = -2 c_t r / (||t||^2 |u_t|)).
Checked by finite differences in ppsum46_known.py.  Adds PROGRESS lines and an in-restart checkpoint (x every CKPT_EVERY iterations)."""
import time, os
import numpy as np
from scipy.optimize import minimize
import ppsum46_lib as P

NF = P.N * P.N
PROGRESS_EVERY = int(os.environ.get('PPSUM_PROGRESS_EVERY', '20'))
CKPT_EVERY = int(os.environ.get('PPSUM_CKPT_EVERY', '50'))


def terms(fs, sec):
    out = []
    for f in fs:
        u = sec.project(P.psi_f_conf(f, sec)); nu = np.linalg.norm(u)
        out.append((u / nu, nu))
    return out


def solve(Phi, t):
    c, *_ = np.linalg.lstsq(Phi, t, rcond=1e-13)
    return c


def loss_grad(x, T, t, sec, tt):
    fs = x.reshape(T, P.N, P.N)
    tm = terms(fs, sec)
    Phi = np.array([a[0] for a in tm]).T
    c = solve(Phi, t)
    r = t - Phi @ c
    L = r @ r / tt
    g = np.empty((T, NF))
    for k, (phi, nu) in enumerate(tm):
        du = -2 * c[k] * r / (tt * nu)
        W = du[sec.conf_rep] * sec.conf_w
        g[k] = P.grad_conf(fs[k], W, sec)[0].ravel()
    return L, g.ravel()


def evaluate(fs, t, sec):
    tm = terms(fs, sec)
    Phi = np.array([a[0] for a in tm]).T
    c = solve(Phi, t)
    return Phi @ c, c, np.array([a[1] for a in tm])


def fit(fs0, t, sec, maxiter=1500, tag='', stop_loss=1e-13, log=print, ckpt=None, nit_done=0):
    """ckpt: path of an npz holding the current x every CKPT_EVERY iterations (resume: pass fs0 from it and nit_done)."""
    fs0 = np.array([f / np.abs(f).max() for f in fs0]); T = len(fs0)
    tt = t @ t; trace = []; it = [nit_done]; t0 = time.time(); best = [np.inf, None]

    def fun(x):
        L, g = loss_grad(x, T, t, sec, tt); trace.append(L)
        if L < best[0]:
            best[0] = L; best[1] = x.copy()
        return L, g

    def cb(intermediate_result):
        it[0] += 1
        if it[0] % PROGRESS_EVERY == 0:
            log(f"PROGRESS fit {tag} T {T} it {it[0]} loss {intermediate_result.fun:.6e} nfev {len(trace)} {time.time()-t0:.0f}s")
        if ckpt is not None and it[0] % CKPT_EVERY == 0:
            np.savez(ckpt + '.tmp.npz', x=intermediate_result.x, nit=it[0], tag=tag, T=T)
            os.replace(ckpt + '.tmp.npz', ckpt)
        if intermediate_result.fun < stop_loss:
            raise StopIteration

    rem = max(1, maxiter - nit_done)
    res = minimize(fun, fs0.ravel(), jac=True, method='L-BFGS-B', callback=cb,
                   options=dict(maxiter=rem, maxfun=int(rem * 1.3), gtol=1e-14, ftol=1e-16, maxcor=30))
    x = res.x if res.fun <= best[0] else best[1]
    fs = x.reshape(T, P.N, P.N)
    fs = np.array([f / np.abs(f).max() for f in fs])
    return dict(fs=fs, loss=float(min(res.fun, best[0])), nit=int(it[0]), nfev=len(trace), msg=str(res.message),
                trace=[float(trace[i]) for i in np.unique(np.geomspace(1, len(trace), 40).astype(int) - 1)], wall=time.time() - t0, tag=tag)


def fit_restarts(inits, t, sec, maxiter=1500, log=print, state=None, save_state=None, ckpt=None):
    """inits: list of (tag, fs0).  state: dict of finished restarts {tag: summary + fs} (resume); save_state(state) is called after each restart.
    Returns the best fit and all restarts' summaries."""
    state = {} if state is None else state
    for tag, fs0 in inits:
        if tag in state:
            log(f"      restart {tag:16s}: done before (loss {state[tag]['loss']:.4e}), skipped")
            continue
        nit0 = 0
        if ckpt is not None and os.path.exists(ckpt):
            z = np.load(ckpt)
            if str(z['tag']) == tag and int(z['T']) == len(fs0):
                fs0 = z['x'].reshape(len(fs0), P.N, P.N); nit0 = int(z['nit'])
                log(f"      restart {tag}: resumed from checkpoint at it {nit0}")
        r = fit(fs0, t, sec, maxiter=maxiter, tag=tag, log=log, ckpt=ckpt, nit_done=nit0)
        state[tag] = {k: r[k] for k in ('tag', 'loss', 'nit', 'nfev', 'msg', 'trace', 'wall')}
        state[tag]['fs'] = r['fs']
        log(f"      restart {tag:16s}: loss {r['loss']:.4e} nit {r['nit']} nfev {r['nfev']} {r['wall']:.0f}s  [{r['msg'][:40]}]")
        if ckpt is not None and os.path.exists(ckpt):
            os.remove(ckpt)
        if save_state is not None:
            save_state(state)
    best = min((state[tag] for tag, _ in inits), key=lambda s: s['loss'])
    summ = [{k: v for k, v in state[tag].items() if k != 'fs'} for tag, _ in inits]
    return best, summ
