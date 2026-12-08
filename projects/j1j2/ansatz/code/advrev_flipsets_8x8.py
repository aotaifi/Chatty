"""Adversarial review (2026-12-08): flip-set relation Lanczos (u<0) vs neighbour-sum (E_L > H_xx) on the 8x8 poor-start pool.
Code convention (s3_lib.step_k): u = 1 + alpha_code (E_L - E).  Claim convention psi' = psi - a (H-E) psi -> a = -alpha_code.
u = c - a B with c = 1 - a (H_xx - E), B = E_L - H_xx.  nsum flip <=> B > 0;  Lanczos flip <=> a B > c.
a > 0 and c < 0 on a row  =>  (B > 0 => u < 0): nsum set inside Lanczos set.  Checks c sign on every pool row and the inclusion."""
import sys, numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code')
L_ = 8
def bonds():
    b1, b2 = [], []
    for r in range(L_):
        for q in range(L_):
            i = r * L_ + q
            b1 += [(i, r * L_ + (q + 1) % L_), (i, ((r + 1) % L_) * L_ + q)]
            b2 += [(i, ((r + 1) % L_) * L_ + (q + 1) % L_), (i, ((r + 1) % L_) * L_ + (q - 1) % L_)]
    b = b1 + b2; return np.array([x for x, _ in b]), np.array([y for _, y in b]), np.array([1.0] * len(b1) + [0.5] * len(b2))
BI, BJ, JB = bonds()
def unpack_words(w): w = np.asarray(w, np.uint64); return (((w[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8) * 2 - 1)
def D0_of(X): return 0.25 * (JB[None, :] * X[:, BI] * X[:, BJ]).sum(1)   # independent of s1_8x8_lib (no jax); row-major PBC, assumed site order
Z = np.load('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/pool/rows.npz')
al, E = float(Z['alpha']), float(Z['E1']); a = -al
EL = Z['EL']; n = len(EL)
D0 = np.concatenate([D0_of(unpack_words(Z['words'][i:i + 50000]).astype(np.float64)) for i in range(0, n, 50000)])
u = 1 + al * (EL - E); c = 1 - a * (D0 - E); B = EL - D0
print('alpha_code', al, 'a_claim', a, 'E', E, '1/a', 1 / a, 'threshold E+1/a', E + 1 / a)
print('u - (c - a B) max abs', np.abs(u - (c - a * B)).max(), ' u vs stored u1 max abs', np.abs(u - Z['u1']).max())
print('H_xx min/max', D0.min(), D0.max(), ' c min/max', c.min(), c.max(), ' rows c>=0:', int((c >= 0).sum()))
b1 = Z['beta'] == 1
for nm, m in (('born_beta1', b1), ('all', np.ones(n, bool))):
    L_ = u[m] < 0; N_ = B[m] > 0
    print(nm, 'n', m.sum(), 'Lanczos', L_.mean(), 'nsum', N_.mean(), 'nsum&~Lanczos', int((N_ & ~L_).sum()), 'Lanczos&~nsum', int((L_ & ~N_).sum()))
    print(nm, ' on Lanczos rows: E_L range', EL[m][L_].min() if L_.any() else None, EL[m][L_].max() if L_.any() else None, ' H_xx range', D0[m][L_].min() if L_.any() else None, D0[m][L_].max() if L_.any() else None, ' c max', c[m][L_].max() if L_.any() else None)
# broken version: flip a's sign (code alpha > 0) -> inclusion must fail
ub = 1 - al * (EL - E); print('BROKEN (alpha sign flipped): nsum&~Lanczos', int(((B > 0) & ~(ub < 0)).sum()), 'of nsum', int((B > 0).sum()))
