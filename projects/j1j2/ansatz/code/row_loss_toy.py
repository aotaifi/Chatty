#!/usr/bin/env python3
"""row_loss_toy.py: CPU toys (seconds) for the review of 'ITEM 3 FIX' (STORAGE_PROBLEM.md, lap-2 signed copy loss).
 A: scalar planted family, rows in R carry m=u (test 1) or m=-u (test 2); loss = c*softplus(-beta m)/beta + w*(amp)^2.
    old row amp (|m|-1)^2 vs signed (m-1)^2; c = kappa W. Descent mu from the test start with annealed beta, plus a global scan.
 B: random graph: row-form sum vs bond-form Born sum for a flip set with clusters: R = B + C, C = 4 sum_{kept bonds inside D}|H|(a_x^2+a_y^2).
 C: ground-state transformation on a random small H: exact <psi|H-E_FN|psi> = sum_kept |H|phi phi (m_x-m_y)^2 - sum_viol |H| a a (g m_x - g m_y)^2 (unordered)."""
import sys; sys.dont_write_bytecode = True
import numpy as np
def sp(x, b): return np.logaddexp(0, -b * x) / b
def loss(u, test, beta, c, w, amp):
    m = u if test == 1 else -u
    A = (abs(m) - 1) ** 2 if amp == 'abs' else (m - 1) ** 2   # target frame: m_target = 1; test 2 target is the planted copy, m=-u
    return c * sp(m, beta) + w * A
def descend(test, c, w, amp, beta_list, steps=300, lr=0.02, clip=0.02):
    u = -1.0 if test == 1 else 1.0
    for b in beta_list:
        for _ in range(steps):
            h = 1e-6; g = (loss(u + h, test, b, c, w, amp) - loss(u - h, test, b, c, w, amp)) / (2 * h)
            u += float(np.clip(-lr * g, -clip, clip))
    return u
betas = np.geomspace(1, 20, 12); ug = np.linspace(-2, 2, 40001)
print('A: scalar planted family (target start: test1 u=-1 should go to u=+1 [mu=0]; test2 u=+1 should go to u=-1 [mu=mu*])')
for c, w in ((4.0, 1.0), (1.0, 1.0), (0.3, 1.0)):
    for amp in ('abs', 'signed'):
        res = []
        for t in (1, 2):
            u = descend(t, c, w, amp, betas); u01 = descend(t, c, w, amp, [0.1] * 12)
            L = loss(ug, t, 20.0, c, w, amp); gm = ug[np.argmin(L)]
            nloc = int(((L[1:-1] < L[:-2]) & (L[1:-1] < L[2:])).sum())
            res.append(f'test{t}: end u={u:+.3f} (beta0.1: {u01:+.3f}) global min u={gm:+.3f} n_local_min={nloc}')
        print(f' c/w={c/w:4.1f} amp={amp:6s} ' + ' | '.join(res))
# B
rng = np.random.default_rng(1); N = 400; Hm = np.triu(rng.random((N, N)) < 0.02, 1) * rng.random((N, N)); Hm = Hm + Hm.T
a = rng.random(N) + .5; s = rng.choice([-1, 1], N); kept = (np.outer(s, s) * Hm) != 0   # kept: s H s<=0 -> treat the sign of H as -s s so all listed bonds are 'kept' ; violating handled in C
D = np.zeros(N, bool); D[rng.choice(N, 40, replace=False)] = True
nb = np.nonzero(D)[0]; D[(nb + 1) % N] = True   # add clustering
Rf = sum(4 * Hm[x, y] * a[x] ** 2 for x in np.nonzero(D)[0] for y in range(N) if Hm[x, y] > 0)
Bf = sum(4 * Hm[x, y] * (a[x] ** 2 if D[x] else a[y] ** 2) for x in range(N) for y in range(x + 1, N) if Hm[x, y] > 0 and D[x] != D[y])
Cf = sum(4 * Hm[x, y] * (a[x] ** 2 + a[y] ** 2) for x in range(N) for y in range(x + 1, N) if Hm[x, y] > 0 and D[x] and D[y])
print(f'B: row form {Rf:.6f}  bond Born {Bf:.6f}  cluster excess {Cf:.6f}  R-(B+C) = {Rf-Bf-Cf:.2e}  C/R = {Cf/Rf:.3f}')
# C
n = 9; Hs = rng.normal(size=(n, n)); Hs = (Hs + Hs.T) / 2; np.fill_diagonal(Hs, rng.normal(size=n))
Hs[rng.random((n, n)) < 0.3] = 0; Hs = np.triu(Hs) + np.triu(Hs, 1).T
w0, v0 = np.linalg.eigh(Hs); psi0 = v0[:, 0]; st = np.sign(psi0 + 1e-3 * rng.normal(size=n)); st[2] *= -1; at = np.abs(psi0) + .05   # imperfect target sign, amplitude a
kp = (st[:, None] * st[None, :] * Hs) <= 0; HF = np.where(kp, Hs, 0.0)
for x in range(n):
    HF[x, x] = Hs[x, x] + sum(Hs[x, y] * st[x] * st[y] * at[y] / at[x] for y in range(n) if y != x and not kp[x, y] and Hs[x, y] != 0)
HF = (HF + HF.T) / 2 if np.allclose(HF, HF.T) else HF
ev, V = np.linalg.eigh(HF); E = ev[0]; phi = np.abs(V[:, 0]); g = phi / at
m = rng.normal(size=n); psi = st * phi * m
lhs = psi @ Hs @ psi - E * (psi @ psi)
rhs = 0.0
for x in range(n):
    for y in range(x + 1, n):
        if Hs[x, y] == 0: continue
        if kp[x, y]: rhs += abs(Hs[x, y]) * phi[x] * phi[y] * (m[x] - m[y]) ** 2
        else: rhs -= abs(Hs[x, y]) * at[x] * at[y] * (g[x] * m[x] - g[y] * m[y]) ** 2
print(f'C: <psi|H-E_FN|psi> = {lhs:.10f}, formula (kept +, violating -) = {rhs:.10f}, diff {lhs-rhs:.1e};  E_FN={E:.5f} E0={w0[0]:.5f}')
# quadratic form Q(m) = <psi|H-E_FN|psi> in m: eigenvalues (indefinite iff E_FN > E0 and the target is not the ground state)
Q = (st[:, None] * phi[:, None]) * (Hs - E * np.eye(n)) * (st[None, :] * phi[None, :]); print(' eig Q(m): min %.4f max %.4f (negative => not convex)' % (np.linalg.eigvalsh(Q)[0], np.linalg.eigvalsh(Q)[-1]))
