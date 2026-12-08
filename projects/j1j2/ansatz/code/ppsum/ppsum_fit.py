"""ppsum_fit.py: fit psi = sum_t c_t S[psi_{f_t}] (free full 16x16 pairings f_t) to a target vector on the full 4x4 S^z=0 space.
Loss = || psi_fit - t ||^2 / ||t||^2 after the optimal coefficients c (variable projection: c by exact least squares at every step, which
contains the optimal global scale); terms are phi_t = S[psi_{f_t}] / ||S[psi_{f_t}]||. L-BFGS (scipy) over all f_t; gradient by the
envelope theorem (r = t - Phi c is orthogonal to every phi_t, so dL/du_t = -2 c_t r / (||t||^2 ||u_t||)).
Checked by finite differences in ppsum_known.py."""
import time
import numpy as np
from scipy.optimize import minimize
import ppsum_lib as P

NF = P.N * P.N


def terms(fs, chi, need_grad=True):
    out = []
    for f in fs:
        psi, G = P.psi_and_adj(f) if need_grad else (P.psi_f(f), None)
        u = P.S(psi, chi); nu = np.linalg.norm(u)
        out.append((u / nu, nu, G))
    return out


def solve(Phi, t):
    c, *_ = np.linalg.lstsq(Phi, t, rcond=1e-13)
    return c


def loss_grad(x, T, t, chi, tt):
    fs = x.reshape(T, P.N, P.N)
    tm = terms(fs, chi)
    Phi = np.array([a[0] for a in tm]).T
    c = solve(Phi, t)
    r = t - Phi @ c
    L = r @ r / tt
    g = np.empty_like(x).reshape(T, NF)
    for k, (phi, nu, G) in enumerate(tm):
        du = -2 * c[k] * r / (tt * nu)
        g[k] = P.grad_f_from_w(P.S_T(du, chi), G).ravel()
    return L, g.ravel()


def evaluate(fs, t, chi):
    tm = terms(fs, chi, need_grad=False)
    Phi = np.array([a[0] for a in tm]).T
    c = solve(Phi, t)
    return Phi @ c, c, np.array([a[1] for a in tm])


def fit(fs0, t, chi, maxiter=1500, tag='', stop_loss=1e-13):
    fs0 = np.array([f / np.abs(f).max() for f in fs0]); T = len(fs0)
    tt = t @ t; trace = []
    def fun(x):
        L, g = loss_grad(x, T, t, chi, tt); trace.append(L); return L, g
    t0 = time.time()
    def cb(intermediate_result):
        if intermediate_result.fun < stop_loss: raise StopIteration
    res = minimize(fun, fs0.ravel(), jac=True, method='L-BFGS-B', callback=cb,
                   options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.3), gtol=1e-14, ftol=1e-16, maxcor=30))
    fs = res.x.reshape(T, P.N, P.N)
    fs = np.array([f / np.abs(f).max() for f in fs])
    return dict(fs=fs, loss=float(res.fun), loss_min_trace=float(min(trace)), nit=int(res.nit), nfev=len(trace), msg=str(res.message),
                trace=[float(trace[i]) for i in np.unique(np.geomspace(1, len(trace), 40).astype(int) - 1)], wall=time.time() - t0, tag=tag)


def fit_restarts(inits, t, chi, maxiter=1500, log=print):
    """inits: list of (tag, fs0). Returns the best fit and all restarts' summaries."""
    best = None; summ = []
    for tag, fs0 in inits:
        r = fit(fs0, t, chi, maxiter=maxiter, tag=tag)
        summ.append({k: r[k] for k in ('tag', 'loss', 'nit', 'nfev', 'msg', 'trace', 'wall')})
        log(f"      restart {tag:14s}: loss {r['loss']:.4e} nit {r['nit']} nfev {r['nfev']} {r['wall']:.0f}s  [{r['msg'][:40]}]")
        if best is None or r['loss'] < best['loss']: best = r
    return best, summ
