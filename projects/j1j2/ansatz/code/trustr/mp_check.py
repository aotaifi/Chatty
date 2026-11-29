"""mp_check.py: extended-precision (numpy longdouble, 64-bit mantissa; own pivoted LU) ln|psi| of the s306 base over all 256 'simple' images at the configurations where pp2_lemma and rbmpp_lib
disagree most, to show the ~1e-10 spread of the float64 evaluators is float64 slogdet round-off (the evaluators are the same formula): error of each evaluator against the longdouble value."""
import sys, os, json, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], 'none']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import test_simple as T, pool_fit as PF, pp2_lemma as PL
LD = np.longdouble
def ludet(A):
    """A (B, n, n) longdouble -> (log|det| (B,), sign (B,)), partial pivoting."""
    A = A.copy(); B, n, _ = A.shape; ld = np.zeros(B, LD); sg = np.ones(B, LD); ar = np.arange(B)
    for k in range(n):
        piv = np.argmax(np.abs(A[:, k:, k]), 1) + k
        sw = piv != k
        if sw.any():
            r1 = A[ar, k, :].copy(); r2 = A[ar, piv, :].copy(); A[ar, k, :] = r2; A[ar, piv, :] = r1; sg = np.where(sw, -sg, sg)
        d = A[:, k, k]; ld += np.log(np.abs(d)); sg = sg * np.sign(d)
        f = A[:, k + 1:, k] / d[:, None]; A[:, k + 1:, k + 1:] -= f[:, :, None] * A[:, None, k, k + 1:]
    return ld, sg
X = T.random_configs(1000, 2); ref = T.Ref(); lr = ref.logpsi(X); p = PL.PP2.from_rbmpp_npz(T.BASE); lp = np.asarray(PL.logB(p, X.astype(np.float64), chunk=64))
d = np.abs(lp.real - lr.real); worst = list(np.argsort(-d)[:6]) + [int(np.argsort(d)[500])]; z = np.load(T.BASE); f = z['f'].astype(LD); b = (z['bre'] + 1j * z['bim']).astype(np.clongdouble); W = (z['Wre'] + 1j * z['Wim']).astype(np.clongdouble)
lat = PL.lattice(8, 'simple'); out = []
for i in worst:
    s = X[i]; Z = (lat.FL[:, None] * s[lat.IMG]).astype(np.int8); order = np.argsort(-Z, 1, kind='stable'); U = order[:, :32]; D = order[:, 32:]
    F = f[U[:, :, None], D[:, None, :]]; ld, sg = ludet(F)
    up = (Z > 0).astype(int); dn = 1 - up; inv = np.sum(up * (np.cumsum(dn, 1) - dn), 1); par = np.where(inv % 2 == 1, -1.0, 1.0).astype(LD)
    th = b[None, :] + Z.astype(np.clongdouble) @ W; lr_ = np.sum(np.log(np.cosh(th)), 1)
    l = ld + lr_.real; m = l.max(); S = np.sum(par * sg * np.exp(l - m) * np.exp(1j * lr_.imag.astype(LD)))
    lmp = float(m + np.log(np.abs(S)))
    out.append(dict(config=int(i), lnpsi_longdouble=lmp, err_pp2_lemma=float(lp[i].real - lmp), err_rbmpp_lib=float(lr[i].real - lmp), diff_pp2_vs_ref=float(lp[i].real - lr[i].real)))
    print(out[-1], flush=True)
json.dump(out, open(sys.argv[1] + '/mp_check.json', 'w'), indent=1)
