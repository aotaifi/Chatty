"""ppsum_known.py: known cases before the loop (output: stdout, last line KNOWN PASS / KNOWN FAIL).
 (1) finite-difference check of the fit gradient (random f, random target);
 (2) FN with the exact ground state as guide = E_0; BROKEN (violating terms not moved to the diagonal) must go below E_0;
 (3) round 1 on the symmetric start: target = exact signed step; warm start {f0, f0^b1, f0^b2} has loss ~ 0 before any iteration
     and the T = 3 fit keeps 100%; BROKEN: rows-only swapped warm start must have loss O(step);
 (4) characters of the start = those of the ground state (all +1)."""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum_lib as P, ppsum_fit as F
OUT = sys.argv[1] if len(sys.argv) > 1 else '/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x4'
ok = True; rng = np.random.default_rng(5); chi = np.ones(P.NG)
E0, gs = P.ground_state()
# (1)
fs = rng.normal(size=(2, 16, 16)); t = P.S(rng.normal(size=P.DIM), chi); tt = t @ t
L, g = F.loss_grad(fs.ravel(), 2, t, chi, tt); worst = 0
for k in range(6):
    d = np.zeros_like(fs.ravel()); i = rng.integers(len(d)); d[i] = 1e-6
    fd = (F.loss_grad(fs.ravel() + d, 2, t, chi, tt)[0] - F.loss_grad(fs.ravel() - d, 2, t, chi, tt)[0]) / 2e-6
    worst = max(worst, abs(fd - g[i]) / (abs(g).max()))
print(f'(1) gradient vs finite differences: max rel err {worst:.1e}'); ok &= worst < 1e-5
# (2)
e_fn = P.fixed_node(gs); e_br = P.fixed_node(gs, broken=True)
print(f'(2) FN(gs guide) - E0 = {e_fn - E0:.1e}; BROKEN {e_br - E0:+.3f}'); ok &= abs(e_fn - E0) < 1e-9 and e_br < E0 - 1e-3
# (3)
z = np.load(os.path.join(OUT, 'start.npz')); f0 = z['f']; v0 = P.psi_f(f0); v0 /= np.linalg.norm(v0)
tgt, a, e1 = P.opt_step(v0); step2 = np.linalg.norm(tgt - v0) ** 2
b1, b2 = P.B1[0], P.B2[0]
warm = [f0, P.swap_f(f0, *b1), P.swap_f(f0, *b2)]
fit0, c, _ = F.evaluate(warm, tgt, chi); res0 = np.linalg.norm(fit0 - tgt) ** 2
brk = [f0, P.swap_f(f0, *b1, rows_only=True), P.swap_f(f0, *b2, rows_only=True)]
fitb, _, _ = F.evaluate(brk, tgt, chi); resb = np.linalg.norm(fitb - tgt) ** 2
print(f'(3) round 1: a {a:+.4f}, E/N {P.energy(v0)/16:.6f} -> {e1/16:.6f}; warm start kept share 1 - {res0/step2:.1e}; BROKEN rows-only kept share {1 - resb/step2:.3f}')
ok &= res0 / step2 < 1e-14 and resb / step2 > 1e-2
# (4)
ch = P.characters(v0); print(f'(4) characters of the start: min {ch.min():+.6f} max {ch.max():+.6f}'); ok &= ch.min() > 1 - 1e-9
print('KNOWN PASS' if ok else 'KNOWN FAIL')
