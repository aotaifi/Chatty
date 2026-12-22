"""ilib.py: imitation loop (docs/designs/2026-12-22_imitation_loop_6x6.md), exact tables, shared by 6x6 and 4x4.
Refit = maximum overlap of the pair-product form with a signed target t (sum n t^2 = 1):  Ov(f) = sum n t psi_f / |psi_f|.
Identity (known case 2): with psi_hat normalised and rho = t/psi, dOv/df_k = Cov_{psi^2}(O_k, rho) =: c_k, so the gradient of |t - psi_hat|^2 = 2(1 - Ov) is -2 c_k.
Gauss-Newton step of the refit (linearise psi(f+d)/psi = 1 + O.d, regress rho on O): d = (S + eps mu)^-1 c / Ov, S = Cov(O, O), mu = largest eigenvalue of S (as fs_lib.ridge_solve).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'fngrad'))
import fs_lib as F


def pass_orb(geo, R, n, ids, osz, f, scale, sqrt_nrm, psi_ids, T_ids, chunk=4096, log=None, lo0=0, hi0=None):
    """exact moments over the orbit representatives ids[lo0:hi0]: OO = sum W Dh Dh^T, O = sum W psi Dh, G[j] = sum W t_j Dh, Ov[j] = sum W psi t_j, nr = sum W psi^2, tt[j] = sum W t_j^2.
    W = n * orbit size; psi, T are the normalised state / targets AT the reps.  Dh = d psi_hat / d f_k at the rep (point-group projected pair product)."""
    npar = f.size; m = T_ids.shape[1]; hi0 = len(ids) if hi0 is None else hi0
    OO = np.zeros((npar, npar)); O = np.zeros(npar); G = np.zeros((m, npar)); Ov = np.zeros(m); tt = np.zeros(m); nr = 0.0; cnt = 0; t0 = time.time()
    for lo in range(lo0, hi0, chunk):
        hi = min(lo + chunk, hi0); sl = ids[lo:hi]; codes = np.ascontiguousarray(np.asarray(R[sl]))
        _, Dp = F.dpsi_chunk(geo, codes, f, scale); Dh = Dp / sqrt_nrm
        W = np.asarray(n[sl], np.float64) * osz[lo:hi]; ps = psi_ids[lo:hi]; Tt = T_ids[lo:hi]; X = Dh * np.sqrt(W)[:, None]
        OO += X.T @ X; O += (W * ps) @ Dh; G += (Tt * W[:, None]).T @ Dh; Ov += (W * ps) @ Tt; tt += (W[:, None] * Tt * Tt).sum(0); nr += float(np.sum(W * ps * ps)); cnt += 1
        if log and cnt % 50 == 0: log(f'pass {hi}/{hi0} (from {lo0}); s per 1e6 reps {(time.time() - t0) / max(hi - lo0, 1) * 1e6:.1f}')
    return dict(OO=OO, O=O, G=G, Ov=Ov, tt=tt, nr=np.array(nr))


def analyse(P):
    """merged moments -> S, c[j] = Cov(O, rho_j), Ov[j]."""
    nr = float(P['nr']); O = P['O'] / nr; S = P['OO'] / nr - np.outer(O, O); S = 0.5 * (S + S.T); Ov = P['Ov'] / nr
    c = P['G'] / nr - Ov[:, None] * O[None, :]
    return S, c, Ov, nr


def gn_dir(S, c, ov, eps):
    x, mu, ev = F.ridge_solve(S, c, eps); return x / ov, mu, ev


def sgn(psi): return np.where(psi >= 0, 1.0, -1.0)


def target_F(sec, st):
    t = sgn(st['psi']) * st['phi']; return t / np.sqrt(np.sum(sec.n * t * t))


def target_H(sec, st):
    a = np.abs(st['psi']); t = sgn(st['psi']) * np.sqrt(a * st['phi']); return t / np.sqrt(np.sum(sec.n * t * t))


def target_T(sec, st):
    """Lanczos step psi + alpha (H - E) psi, alpha minimising the Rayleigh quotient in span{psi, (H-E)psi} (exact 2x2)."""
    psi = st['psi']; Hp = sec.Hv(psi); E = float(np.sum(sec.n * psi * Hp)); w = Hp - E * psi; m2 = float(np.sum(sec.n * w * w)); Hw = sec.Hv(w); m3p = float(np.sum(sec.n * w * Hw))
    from scipy.linalg import eigh
    ev, V = eigh(np.array([[E, m2], [m2, m3p]]), np.array([[1.0, 0], [0, m2]])); al = V[1, 0] / V[0, 0]
    t = psi + al * w; return t / np.sqrt(np.sum(sec.n * t * t)), al


def target_perm(sec, st, ids, osz_unused, pidx, nbins=10, seed=5):
    """broken target: rho = phi/|psi| permuted among orbit representatives of the same |psi|^2 decile (equal-count deciles of |psi|^2 over the reps), extended to all members of each orbit
    (so the target stays A1 symmetric); t = sign(psi) |psi| rho_perm, normalised."""
    a = np.abs(st['psi']); rho = st['phi'] / np.maximum(a, 1e-15); rng = np.random.default_rng(seed)
    q = a[ids] ** 2; order = np.argsort(q, kind='stable'); rp = rho[ids].copy(); edges = np.linspace(0, len(ids), nbins + 1).astype(int)
    for b in range(nbins):
        blk = order[edges[b]:edges[b + 1]]; rp[blk] = rho[ids][rng.permutation(blk)]
    rep_of = np.asarray(pidx).min(axis=0)                       # orbit representative of every config (= min over the point-group images)
    full = np.empty(len(a)); full_rho = np.zeros(len(a)); full_rho[ids] = rp; full_rho = full_rho[rep_of]
    t = sgn(st['psi']) * a * full_rho; return t / np.sqrt(np.sum(sec.n * t * t))


def overlap(sec, t, raw):
    return float(np.sum(sec.n * t * raw) / np.sqrt(np.sum(sec.n * raw * raw)))
