"""pp8_tinv_known.py NPZ [NPZ ...]: known cases of the translation-invariant pairing (FN-lead 12-08) on trained/smoke npz files and on random g.
(1) random g (seed 0) for each bc: f = f^T exactly, covariance f(Ti,Tj) = s(i)s(j) f(i,j) exactly (0); BROKEN: the same G without the fold sign
    (bc treated as periodic in the build) tested against the antiperiodic covariance -> must fail (error O(1) at the boundary pairs).
(2) per npz: stored f == A g_theta (bitwise up to 1e-15), pp2_lemma.PP2.from_rbmpp_npz(npz) logB == rbmpp_lib logpsi of the same full f (abs diff incl. phase),
    and the spin state is translation invariant: psi(T sigma)/psi(sigma) is one constant over 64 random configurations (spread printed), for T = x and y unit shifts;
    BROKEN: the same check on a random full (non-invariant) f must show a spread O(1).
Last line KNOWN PASS / KNOWN FAIL."""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import pp8_tinv as TV, rbmpp_lib as R, pp2_lemma as PL
L = 8; N = 64; ok = True
for bc in ((1, 1), (1, -1), (-1, -1)):
    A, d = TV.build(L, bc); f = (A @ np.random.default_rng(0).normal(size=A.shape[1])).reshape(N, N)
    e_sym = np.abs(f - f.T).max(); e_cov = TV.covariance_error(f, L, bc)
    Ab, _ = TV.build(L, (1, 1)); fb = (Ab @ np.random.default_rng(0).normal(size=Ab.shape[1])).reshape(N, N); e_br = TV.covariance_error(fb, L, bc)
    good = e_sym == 0 and e_cov == 0 and (bc == (1, 1) or e_br > 1e-3); ok &= good
    print(f'(1) bc {bc} P {A.shape[1]} |f-f^T| {e_sym:.1e} covariance {e_cov:.1e} BROKEN(no fold sign) covariance {e_br:.3e} {"ok" if good else "FAIL"}')


def trans_spread(logpsi, X):
    out = []
    for ax, ay in ((1, 0), (0, 1)):
        T, _ = TV.translate_perm(L, ax, ay); Y = np.empty_like(X); Y[:, T] = X     # (T sigma)(T i) = sigma(i)
        r = np.array([complex(logpsi(y) - logpsi(x)) for x, y in zip(X, Y)])
        out.append(max(np.ptp(r.real), np.abs(np.exp(1j * r.imag) - np.exp(1j * r.imag[0])).max()))
    return max(out)


X = np.asarray(R.random_configs(N, 64, 7))
lat = R.Lattice(L, 0.5, 'none'); fn = R.make_fns(lat, jnp.float64, False)
for path in sys.argv[1:]:
    z = np.load(path); bc = tuple(int(b) for b in z['bc']); A, _ = TV.build(L, bc)
    e_store = np.abs(z['f'] - (A @ z['g_theta']).reshape(N, N)).max()
    q = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}; p = PL.PP2.from_rbmpp_npz(path)
    a = np.array([complex(fn['logpsi'](q, x)) for x in X]); b = np.asarray(PL.logB(p, jnp.asarray(X)))
    dd = a - b; e_lb = max(np.abs(dd.real).max(), np.abs(np.exp(1j * dd.imag) - 1).max())
    sp = trans_spread(lambda s: fn['logpsi'](q, jnp.asarray(s)), X)
    qb = dict(q); qb['f'] = jnp.asarray(np.random.default_rng(1).normal(size=(N, N)) * 0.1); spb = trans_spread(lambda s: fn['logpsi'](qb, jnp.asarray(s)), X)
    good = e_store < 1e-14 and e_lb < 1e-12 and sp < 1e-10 and spb > 1e-3; ok &= good
    print(f'(2) {path} bc {bc} proj {p.proj} nI {p.lat.nI} |f - A g| {e_store:.1e} |logB(lemma) - logpsi(full f)| {e_lb:.1e} translation spread {sp:.1e} BROKEN(random full f) spread {spb:.2e} {"ok" if good else "FAIL"}')
print('KNOWN PASS' if ok else 'KNOWN FAIL')
