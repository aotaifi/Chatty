"""Adversarial review (2026-12-08), blurred-fit claims A/D at 8x8: per-row bound alpha[(H_xx - E) + sqrt(N_c sum_y H_xy^2)] on the r8x8_poor pool
(beta = 1 rows = Born of psi_0), and |g| <= |d| = |alpha (E_L - E)| (since sqrt(psi^2 + S^2) >= |psi|).  No neighbour re-evaluation (S_x not computed).
Run: python3 advrev_blurfit_8x8.py  (CPU, ~1 min)."""
import numpy as np
P = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/'
z = np.load(P + 'pool/rows.npz'); t = np.load(P + 'targets/out/rows.npz')
alpha = -float(z['alpha']); E = float(z['E1'])
assert np.array_equal(z['words'], t['words'])
L = 8; b = []
for r in range(L):
    for c in range(L):
        i = r * L + c
        b += [(i, r * L + (c + 1) % L, 1.0), (i, ((r + 1) % L) * L + c, 1.0), (i, ((r + 1) % L) * L + (c + 1) % L, .5), (i, ((r + 1) % L) * L + (c - 1) % L, .5)]
BI = np.array([x[0] for x in b], np.uint64); BJ = np.array([x[1] for x in b], np.uint64); JB = np.array([x[2] for x in b])
m = z['beta'] == 1.0; w = z['words'][m]; EL = t['EL'][m]
si = ((w[:, None] >> BI[None, :]) & np.uint64(1)).astype(np.int8); sj = ((w[:, None] >> BJ[None, :]) & np.uint64(1)).astype(np.int8)
assert np.all(((w[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).sum(1) == 32)
anti = si != sj; Hxx = 0.25 * np.sum(JB * np.where(anti, -1, 1), 1); Nc = anti.sum(1); H2 = np.sum(np.where(anti, (JB / 2) ** 2, 0), 1)
bound = alpha * ((Hxx - E) + np.sqrt(Nc * H2)); d = np.abs(alpha * (EL - E))
print(f'8x8 r8x8_poor beta=1 rows {m.sum()}: alpha_code={z["alpha"]:.4f} -> alpha={alpha:.4f}, E={E:.4f}; H_xx - E in [{(Hxx - E).min():.2f},{(Hxx - E).max():.2f}]; N_c in [{Nc.min()},{Nc.max()}]')
print(f'bound per row: min {bound.min():.2f} median {np.median(bound):.2f} max {bound.max():.2f};  Neel value {alpha * (-16 - E + 64):.2f}; stripe (n1=64,n2=128) {alpha * (48 - 32 - 32 - E + np.sqrt(192 * 24)):.2f}')
print(f'|g| <= |d| on Born: median {np.median(d):.4f} q99 {np.quantile(d, .99):.3f} max {d.max():.2f}; rows with |d| > row bound: {int((d > bound).sum())} ({(d > bound).mean():.2e}) [|d| unbounded in principle; these rows need S_x]')
print(f'(H_xx - E) Born q01/q99 {np.quantile(Hxx - E, [.01, .99]).round(2)} ratio {np.quantile(Hxx - E, .99) / np.quantile(Hxx - E, .01):.2f};  sum_y H_xy^2 q01/q99 {np.quantile(H2, [.01, .99]).round(3)}')
