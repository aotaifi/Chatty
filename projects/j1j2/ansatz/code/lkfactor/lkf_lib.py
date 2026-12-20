"""lkf_lib.py: the kept Lanczos factor chi(f, beta) = [1 + beta (H - E_a)] D_f, D_f = fully point-group projected pair product, refitted each round
by EXACT infidelity in the exact T x flip sector (function space, inner product sum_u n_u a_u b_u).  Any L (4: 441 reps, 6: 126M reps).
Reuses fngrad/fs_lib.py (psi tables, derivative of the projected pair product) and symK6/symk6lib.py (H on the sector).

Round k (item 4 of EXACT TABLES, theory doc 98f; stored share as in astra_lost_part_20261217 lost_part_check.py):
   y_k      = normalised stored state;  t_{k+1} = normalise(y_k - tau (H y_k - E(y_k) y_k))       [Lanczos step from the CURRENT state]
   (f, beta)_{k+1} = argmin || y(f, beta) - t_{k+1} ||^2     (beta eliminated exactly: linear in beta at fixed f)
   stored share_{k+1} = 1 - || y_{k+1} - t_{k+1} ||^2 / || y_k - t_{k+1} ||^2
E_a is FIXED to the variational energy of the plain pair product at the start of the loop (theory item 91b).
Hsign = -1: broken H (exchange terms with the wrong sign), used only for the deliberately broken control.
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ('fngrad', 'symK6', 'ampstep6'): sys.path.insert(0, os.path.join(HERE, '..', sub))
import fs_lib as F, symk6lib as S


class Fam:
    def __init__(self, geo, sec, pidx, Hsign=1.0, log=print, scale=None, gs=None):
        self.geo, self.sec, self.pidx, self.N = geo, sec, pidx, geo.N
        self.ctx = F.Ctx(geo, sec, pidx, tol=1e-11, log=lambda *a: None, scale=scale)
        self.n = sec.n.astype(np.float64); self.Hsign = Hsign; self.log = log; self.nH = 0; self.ntab = 0; self.ngrad = 0
        self.gs = None if gs is None else gs / np.sqrt(self.dot(gs, gs))
        self.E0 = sec.E0
        self.codes = None

    # ---- linear algebra in the exact metric
    def dot(self, a, b): return float(np.sum(self.n * a * b))

    def H(self, v):
        self.nH += 1; hv = self.sec.Hv(v)
        if self.Hsign < 0: hv = 2.0 * self.sec.d0 * v - hv          # d0 v - offdiag(v)
        return hv

    def psi_raw(self, f):
        self.ntab += 1; return self.ctx.psi_raw(np.ascontiguousarray(f, np.float64))

    def Dpsi(self, f):
        """(N^2 columns) derivative of the projected pair product at ALL reps (small L only; large L goes through the orbit-rep pass)."""
        self.ngrad += 1
        if self.codes is None: self.codes = np.ascontiguousarray(np.asarray(self.sec.R))
        _, Dp = F.dpsi_chunk(self.geo, self.codes, f, self.ctx.scale); return Dp

    # ---- state functions
    def energy(self, v):
        hv = self.H(v); return self.dot(v, hv) / self.dot(v, v)

    def chi_raw(self, f, beta, Ea):
        p = self.psi_raw(f); Kp = self.H(p) - Ea * p; return p + beta * Kp

    def normalise(self, v): return v / np.sqrt(self.dot(v, v))

    def stats(self, y, label=''):
        hy = self.H(y); E = self.dot(y, hy); r = hy - E * y; out = dict(E_var=E, dE_site=(E - self.E0) / self.N, variance=self.dot(r, r))
        if self.gs is not None: out['infid_gs'] = 1.0 - self.dot(y, self.gs) ** 2
        return out

    def step_target(self, y, tau):
        hy = self.H(y); E = self.dot(y, hy); return self.normalise(y - tau * (hy - E * y)), E

    # ---- loss and gradient of the exact infidelity, beta eliminated
    def beta_opt(self, p, Kp, t):
        aa = self.dot(p, p); ab = self.dot(p, Kp); bb = self.dot(Kp, Kp); ta = self.dot(t, p); tb = self.dot(t, Kp)
        den = ta * bb - tb * ab
        return (tb * aa - ta * ab) / den if abs(den) > 0 else 0.0

    def loss_grad(self, f, t, Ea, beta_fixed=None, want_grad=True):
        p = self.psi_raw(f); Hp = self.H(p); Kp = Hp - Ea * p
        beta = self.beta_opt(p, Kp, t) if beta_fixed is None else beta_fixed
        c = p + beta * Kp; nc = np.sqrt(self.dot(c, c)); y = c / nc; ov = self.dot(y, t)
        if ov < 0: y = -y; ov = -ov; sg = -1.0
        else: sg = 1.0
        loss = 2.0 - 2.0 * ov
        if not want_grad: return loss, None, beta, y
        adj = -2.0 * (t - ov * y) / nc * sg                    # dloss / dc  (c = sg * y * nc)
        w = adj + beta * (self.H(adj) - Ea * adj)              # M adj  (M = 1 + beta (H - Ea), symmetric)
        Dp = self.Dpsi(f); gf = Dp.T @ (self.n * w)
        return loss, gf.reshape(self.N, self.N), beta, y

    # ---- plain pair-product energy minimisation (base state)
    def energy_grad(self, f):
        p = self.psi_raw(f); Hp = self.H(p); nrm = self.dot(p, p); E = self.dot(p, Hp) / nrm
        Dp = self.Dpsi(f); g = 2.0 * Dp.T @ (self.n * (Hp - E * p)) / nrm
        return E, g.reshape(self.N, self.N)

    def optimise_base(self, f0, maxiter=3000):
        N = self.N; cnt = [0]
        def fun(z):
            E, g = self.energy_grad(z.reshape(N, N)); cnt[0] += 1; return E, g.ravel()
        r = minimize(fun, f0.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxfun=4 * maxiter, maxcor=30, ftol=1e-15, gtol=1e-11))
        return r.x.reshape(N, N), r

    # ---- metric (Fubini-Study Gram of the derivatives) for preconditioning and for the first-order share
    def tangent_metric(self, f):
        p = self.psi_raw(f); nrm = self.dot(p, p); Dp = self.Dpsi(f) / np.sqrt(nrm); ph = p / np.sqrt(nrm)
        X = Dp * np.sqrt(self.n)[:, None]; OO = X.T @ X; O = (self.n * ph) @ Dp
        Sm = OO - np.outer(O, O); return 0.5 * (Sm + Sm.T), Dp, ph

    def precond(self, Sm, eps=1e-6, scale=np.sqrt(0.5)):
        ev, V = np.linalg.eigh(Sm); ev = np.maximum(ev, 0.0); mu = ev[-1]
        return V @ np.diag(scale * (ev + eps * mu) ** -0.5) @ V.T

    def fit(self, f_start, t, Ea, R=None, beta_fixed=None, maxiter=500, maxfun=None, trace=None, gtol=1e-12, ftol=1e-15):
        N = self.N; cnt = [0]
        Rm = np.eye(N * N) if R is None else R
        def fun(u):
            f = f_start + (Rm @ u).reshape(N, N); loss, gf, beta, y = self.loss_grad(f, t, Ea, beta_fixed); cnt[0] += 1
            if trace is not None: trace.append((cnt[0], loss))
            return loss, Rm.T @ gf.ravel()
        r = minimize(fun, np.zeros(N * N), jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxfun=maxfun or 3 * maxiter, maxcor=30, ftol=ftol, gtol=gtol))
        f = f_start + (Rm @ r.x).reshape(N, N)
        loss, _, beta, y = self.loss_grad(f, t, Ea, beta_fixed, want_grad=False)
        return f, beta, y, loss, r, cnt[0]

    # ---- one full loop
    def loop(self, f0, tau, rounds, kept=True, R=None, maxiter=500, maxfun=None, log=None):
        """kept=True: chi(f, beta), beta refitted;  kept=False: plain pair product (beta = 0), the same loop."""
        y0 = self.normalise(self.psi_raw(f0)); Ea = self.energy(y0)
        out = [dict(round=0, **self.stats(y0), beta=0.0)]; f = f0.copy(); y = y0
        for k in range(1, rounds + 1):
            t, Ek = self.step_target(y, tau); step2 = self.dot(y - t, y - t)
            tr = []
            f, beta, ynew, loss, r, nev = self.fit(f, t, Ea, R=R, beta_fixed=None if kept else 0.0, maxiter=maxiter, maxfun=maxfun, trace=tr)
            row = dict(round=k, share=1.0 - loss / step2, fit_loss=loss, step_norm2=step2, beta=beta, E_y_before=Ek, nfev=nev, nit=int(r.nit), gnorm=float(np.linalg.norm(r.jac)),
                       converged=bool(r.success), msg=str(r.message), **self.stats(ynew))
            out.append(row); y = ynew
            if log: log(json.dumps(row))
        return out, f, Ea
