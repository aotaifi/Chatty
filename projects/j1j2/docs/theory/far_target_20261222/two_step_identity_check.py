# Toy check of item 114: gradient of the log fidelity toward T = (1 + b (H - E))^2 psi, at the state psi the steps act on.
# Claim: d log F / d theta = (2 b dE + b^2 d sigma2) / (1 + b^2 sigma2), with sigma2 = <(H - E)^2>.  No project code, no network.
import numpy as np
rng = np.random.default_rng(0)
n, p, b = 40, 7, -0.13
H = rng.normal(size=(n, n)); H = (H + H.T) / 2
A = rng.normal(size=(n, p)); c = rng.normal(size=n)
psi = lambda th: np.tanh(A @ th + c) + 0.3 * (A @ th) ** 2      # a nonlinear real form
def E(th):
    v = psi(th); return v @ H @ v / (v @ v)
def sig2(th):
    v = psi(th); e = E(th); w = H @ v - e * v; return w @ w / (v @ v)
def grad(f, th, h=1e-6):
    g = np.zeros(p)
    for k in range(p):
        d = np.zeros(p); d[k] = h; g[k] = (f(th + d) - f(th - d)) / (2 * h)
    return g
th0 = rng.normal(size=p) * 0.3
v0 = psi(th0); e0 = E(th0); s2 = sig2(th0)
M = np.eye(n) + b * (H - e0 * np.eye(n))
for steps in (1, 2):
    T = np.linalg.matrix_power(M, steps) @ v0
    logF = lambda th: np.log((psi(th) @ T) ** 2 / ((psi(th) @ psi(th)) * (T @ T)))
    lhs = grad(logF, th0)
    rhs = b * grad(E, th0) if steps == 1 else (2 * b * grad(E, th0) + b * b * grad(sig2, th0)) / (1 + b * b * s2)
    print(f"steps {steps}: max |lhs - rhs| = {np.abs(lhs - rhs).max():.2e}   max |lhs| = {np.abs(lhs).max():.2e}")
# broken version: drop the variance term for two steps; must NOT agree
T = M @ M @ v0
logF = lambda th: np.log((psi(th) @ T) ** 2 / ((psi(th) @ psi(th)) * (T @ T)))
print(f"broken (no variance term): max diff = {np.abs(grad(logF, th0) - 2 * b * grad(E, th0) / (1 + b * b * s2)).max():.2e}")
