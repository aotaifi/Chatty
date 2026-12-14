"""fgtab.py: table-side helpers for the FN-gradient-in-class step: kept-bond sum K, Jacobi factor (fj_fix mode b1), model gradients D(rho), Lanczos and joint factors."""
import os, sys
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); sys.path.insert(0, os.path.join(HERE, '..', 'ampstep6'))
import symk6lib as S, amplib as AL


@njit(parallel=True, cache=True)
def _kept(indptr, idx, J1h, J2h, s, a, out):
    """K(x) = sum over kept bonds (s_x s_y = -1) of (J/2) a_y / a_x"""
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if s[j] != si: acc += (J2h if (k & 1073741824) else J1h) * a[j] / a[i]
        out[i] = acc


@njit(parallel=True, cache=True)
def _pairsum(indptr, idx, J1h, J2h, s, a, rho2, h, out):
    """out(x) = rho_x^2 sum_{y in sf(x)} (J/2) (psi_y/psi_x) (h_y - h_x), psi signed (s a): walker-free pair form, for the identity check"""
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if s[j] == si: acc += (J2h if (k & 1073741824) else J1h) * (a[j] / a[i]) * (h[j] - h[i])
        out[i] = rho2[i] * acc


def jacobi_b1(amp, psi, E_FN, EL, Dg):
    """fj_fix mode b1 with E' = E_FN: f = ln K - ln(D - E'), rows without kept bonds -> f_min (1e-4 quantile), |f| capped at f0 = Born 0.9999 quantile.
    returns fcap (so that the factor is exp(c * fcap)), info"""
    sec = amp.sec; s = amp.signs(psi); a = np.abs(psi); a = a / np.sqrt(np.sum(sec.n * a * a)); a = np.maximum(a, 1e-15)
    K = np.empty(sec.D); _kept(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, K)
    den = Dg - E_FN; dmin = float(den.min()); assert dmin > 0, dmin
    bad = ~(K > 0); f = np.empty(sec.D)
    with np.errstate(divide='ignore'): f[:] = np.log(np.where(bad, 1.0, K)) - np.log(den)
    fmin = float(np.quantile(f[~bad][::37], 1e-4)); f[bad] = fmin
    p = sec.n * a * a; p /= p.sum(); o = np.argsort(np.abs(f)); cw = np.cumsum(p[o]); f0 = float(np.abs(f)[o][min(np.searchsorted(cw, 0.9999 * cw[-1]), sec.D - 1)]); del o, cw
    fcap = np.sign(f) * np.minimum(np.abs(f), f0)
    return fcap, dict(n_no_kept=int(bad.sum()), f_min=fmin, f0=f0, den_min=dmin, K_min_pos=float(K[~bad].min()), born_rms_fcap=float(np.sqrt(np.sum(p * fcap ** 2))))


def g_model(amp, psi, rho):
    """true-gradient formula with rho replaced by a model (signed psi_y): out(z) = sum_sf (J/2) psi_y (rho_y^2 - rho_z^2)"""
    sec = amp.sec; s = amp.signs(psi); a = np.abs(psi); a = a / np.sqrt(np.sum(sec.n * a * a)); a = np.maximum(a, 1e-15)
    out = np.empty(sec.D); AL._grad_g(amp.indptr, amp.idx, sec.J1h, sec.J2h, s, a, rho * rho, out); return out


def lanczos_beta(amp, psi, Hp=None):
    """state psi + beta H psi of the 2-dimensional Krylov space with the lowest energy: returns beta, E_var(Lanczos state)"""
    sec = amp.sec; Hp = sec.Hv(psi) if Hp is None else Hp
    E = float(np.sum(sec.n * psi * Hp)); h2 = float(np.sum(sec.n * Hp * Hp)); HHp = sec.Hv(Hp); h3 = float(np.sum(sec.n * Hp * HHp))
    A = np.array([[E, h2], [h2, h3]]); B = np.array([[1.0, E], [E, h2]]); ev, ec = S.scipy_eigh(A, B)
    return float(ec[1, 0] / ec[0, 0]), float(ev[0])


@njit(parallel=True, cache=True)
def _tapply(indptr, idx, J1h, J2h, s, a, rho, invden, out):
    """(T rho)(x) = (D_x - E)^-1 sum_kept (J/2) (a_y / a_x) rho_y   (T = (D - E_FN)^-1 B in the amplitude ratio frame)"""
    for i in prange(a.shape[0]):
        acc = 0.0; si = s[i]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & 1073741823
            if s[j] != si: acc += (J2h if (k & 1073741824) else J1h) * a[j] * rho[j]
        out[i] = acc / a[i] * invden[i]
