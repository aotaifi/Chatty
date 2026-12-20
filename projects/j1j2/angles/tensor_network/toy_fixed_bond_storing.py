"""Toy check of notebook step S3 (tensor angle, 2026-12-20).

Identity: for any differentiable family psi_theta, the log-fidelity gradient of storing
psi1 = (1 + beta (H - E)) psi_theta0 equals beta * dE/dtheta at theta0.  So at a stationary point
of the energy, max-fidelity storing at FIXED bond moves the state only at second order in beta,
while storing into a LARGER bond (a family in which psi0 is not stationary) moves it at first order.

Model: J1-J2 open chain, 8 sites, J2 = 0.2; family: open real MPS with bond chi.
Prediction (written before running): slope d log(move) / d log(beta) ~ 2 at the chi=2 optimum (fixed bond),
~ 1 for the control (chi=2 at a random, non-stationary point) and ~ 1 for growth (chi=4 fit of psi1).
2nd run (after the padding saddle, see NOTE): energy change of SVD truncation to chi=2 at the optimum >= 0 (no gain),
of SVD truncation to chi=4 negative and linear in beta (first-order gain), share of the exact step's gain O(1).
"""
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(7)
N, J2 = 8, 0.2  # 0.5 is the Majumdar-Ghosh point: exact chi=2 ground state, step does nothing (first run)
sx = np.array([[0, .5], [.5, 0]]); sy = np.array([[0, -.5j], [.5j, 0]]); sz = np.diag([.5, -.5])


def op(o, i):
    m = np.eye(1)
    for k in range(N):
        m = np.kron(m, o if k == i else np.eye(2))
    return m


H = np.zeros((2**N, 2**N), complex)
for i in range(N):
    for d, J in ((1, 1.0), (2, J2)):
        if i + d < N:
            for s in (sx, sy, sz):
                H += J * op(s, i) @ op(s, i + d)
H = H.real


def shapes(chi):
    dims = [min(chi, 2**k, 2**(N - k)) for k in range(N + 1)]
    return [(dims[k], 2, dims[k + 1]) for k in range(N)]


def state(theta, chi):
    v = np.ones((1, 1)); p = 0
    for (a, d, b) in shapes(chi):
        T = theta[p:p + a * d * b].reshape(a, d, b); p += a * d * b
        v = np.einsum('xa,adb->xdb', v, T).reshape(-1, b)
    return v[:, 0]


def npar(chi):
    return sum(a * d * b for a, d, b in shapes(chi))


def energy(theta, chi):
    v = state(theta, chi); return v @ H @ v / (v @ v)


def nrm(v):
    return v / np.linalg.norm(v)


def fit(target, theta_start, chi):
    t = nrm(target)
    f = lambda th: -(state(th, chi) @ t) ** 2 / (state(th, chi) @ state(th, chi))
    r = minimize(f, theta_start, method='BFGS', options={'gtol': 1e-13, 'maxiter': 20000})
    return nrm(state(r.x, chi))


def step(v, beta):
    v = nrm(v); E = v @ H @ v
    return v + beta * (H @ v - E * v)


def move(v0, v1):  # gauge- and sign-free distance between normalized states
    return np.sqrt(max(0.0, 1 - (v0 @ v1) ** 2))


chi = 2
best = None
for trial in range(6):
    th0 = rng.normal(size=npar(chi)) * 0.5
    r = minimize(energy, th0, args=(chi,), method='BFGS', options={'gtol': 1e-12, 'maxiter': 50000})
    if best is None or r.fun < best.fun:
        best = r
th_opt = best.x
g = np.linalg.norm(minimize(energy, th_opt, args=(chi,), method='BFGS', options={'maxiter': 0}).jac)
print(f"chi=2 optimum E={best.fun:.10f}  |grad|={g:.2e}  exact E0={np.linalg.eigvalsh(H)[0]:.10f}")

th_rand = rng.normal(size=npar(chi)) * 0.5
# embed the chi=2 optimum into chi=4 by zero padding
def pad(theta2):
    out = []; p = 0
    for (a2, d, b2), (a4, _, b4) in zip(shapes(2), shapes(4)):
        T = theta2[p:p + a2 * d * b2].reshape(a2, d, b2); p += a2 * d * b2
        U = np.zeros((a4, d, b4)); U[:a2, :, :b2] = T
        U += 1e-6 * rng.normal(size=U.shape)  # break the zero-padding saddle
        out.append(U.ravel())
    return np.concatenate(out)

v_opt = nrm(state(th_opt, 2)); v_rand = nrm(state(th_rand, 2))


def ttsvd(v, chi):  # canonical (SVD) truncation of a full vector to an open MPS of bond chi
    rest = v.reshape(1, -1); mats = []
    for k in range(N - 1):
        a = rest.shape[0]
        U, S, Vt = np.linalg.svd(rest.reshape(a * 2, -1), full_matrices=False)
        r = min(chi, len(S)); mats.append(U[:, :r].reshape(a, 2, r)); rest = S[:r, None] * Vt[:r]
    out = np.ones((1, 1))
    for T in mats:
        out = np.einsum('xa,adb->xdb', out, T).reshape(-1, T.shape[2])
    return nrm((out @ rest).ravel())


E = lambda v: v @ H @ v
E0 = E(v_opt)
# NOTE (2nd run): growth by a BFGS fidelity fit from the zero-padded chi=4 point does not move (first run's column):
# zero padding is a saddle, the new directions enter at second order. Growth is therefore done as in TEBD:
# exact step, then SVD truncation to chi=4. The same SVD truncation to chi=2 is the 'simple update' analogue.
print("beta    move fixed-bond fit@opt  move control@random  dE SVD->chi=2 @opt   dE SVD->chi=4 (growth)  dE exact step")
rows = []
for beta in (-3e-2, -1e-2, -3e-3, -1e-3):
    v1 = step(v_opt, beta)
    a = move(v_opt, fit(v1, th_opt, 2))
    b = move(v_rand, fit(step(v_rand, beta), th_rand, 2))
    d2 = E(ttsvd(v1, 2)) - E0; d4 = E(ttsvd(v1, 4)) - E0; dx = E(nrm(v1)) - E0
    rows.append((abs(beta), a, b, d2, d4, dx))
    print(f"{beta:.0e}   {a:.3e}               {b:.3e}             {d2:+.3e}            {d4:+.3e}             {dx:+.3e}")
R = np.array(rows)
for k, name in ((2, 'control move'), (4, '-dE growth chi=4'), (5, '-dE exact step')):
    s = np.polyfit(np.log(R[:, 0]), np.log(np.abs(R[:, k])), 1)[0]
    print(f"slope {name}: {s:.2f}")
print("dE SVD->chi=2 at the optimum must be >= 0 (chi=2 optimum is the family minimum): min over beta =", R[:, 3].min())
print("share of the exact step's gain kept by growth chi=4 at |beta|=1e-3:", R[-1, 4] / R[-1, 5])
