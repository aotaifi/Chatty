"""Adversarial review (2026-12-08), extra 4x4 checks: item 3 (single-flip-stable multi-row sign error at EXACT amplitudes) and
item 6 (when sign correction and energy gain stop in a stored loop with copy error).  Reuses the setup and helpers of advrev_4x4_signsteps.py."""
import sys
src = open('/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/advrev_4x4_signsteps.py').read()
setup = src[:src.index('# ---------------- item 1')]
helpers = src[src.index('def seq_relax'):src.index('a_t = np.abs(psi0)')]
lz = src[src.index('def lanczos_alpha'):src.index('base = s0 * a0')]
exec(setup); exec(helpers); exec(lz)
s0 = np.sign(psi0); a0 = np.abs(psi0)
print('[3x] exact amplitudes |psi0|, sequential single-flip relaxation from corrupted signs:')
for name, start in (('random signs', rng.choice([-1, 1], D)),
                    ('GS with 5% rows flipped', np.where(rng.random(D) < 0.05, -s0, s0)),
                    ('GS with spin-pattern cluster flipped (sites 0,1,4,5 all up)', np.where((spin[:, [0, 1, 4, 5]] == 1).all(1), -s0, s0)),
                    ('GS with sign of sites 0,5 product flipped where both up', np.where((spin[:, 0] == 1) & (spin[:, 5] == 1), -s0, s0))):
    sR, Es = seq_relax(start, a0); g = np.sign(sR @ s0) or 1; wrong = sR * g != s0
    print(f'   {name}: start E {Es[0]:.5f} -> single-flip min E {Es[-1]:.6f} (E0 {E0:.6f}); nsum rows {int(nsum_set(sR, a0).sum())}; wrong rows {int(wrong.sum())}, their Born weight {born0[wrong].sum():.4e}')
    if wrong.any():
        # every single flip raises E; the joint flip of the wrong set lowers it to E0
        sg = 4 * a0 * sR * field(sR, a0) / (a0 @ a0)
        print(f'      min single-flip dE on wrong rows {sg[wrong].min():.3e} (>0); joint flip of all wrong rows: dE {E0 - Es[-1]:.3e}')
        p = sR * a0; p = p / np.linalg.norm(p); k = 0
        for k in range(1, 201):
            al, Ep = lanczos_alpha(p); p = p - al * (H @ p - Ep * p); p /= np.linalg.norm(p)
            if not ((np.sign(p) * np.sign(p @ psi0) != s0) & (born0 > 1e-14)).any(): break
        print(f'      exact one-step Lanczos (a re-optimised) from it: wrong-sign rows gone after {k} steps, E - E0 = {energy(p) - E0:.2e}')
base = s0 * a0 * np.exp(0.4 * np.random.default_rng(11).standard_normal(D))
def loop(psi, n_rounds, eps_abs, eps_rel, seed, step=True):
    g = np.random.default_rng(seed); p = psi / np.linalg.norm(psi); out = []; flips_by_noise = 0
    for k in range(n_rounds):
        if step:
            al, Ep = lanczos_alpha(p); q = p - al * (H @ p - Ep * p)
        else: q = p.copy()
        q /= np.linalg.norm(q); q0 = q.copy()
        q = q * (1 + eps_rel * g.standard_normal(D)) + eps_abs * g.standard_normal(D) / np.sqrt(D); q /= np.linalg.norm(q)
        flips_by_noise += int((np.sign(q) != np.sign(q0)).sum())
        sg = np.sign(q) * np.sign(q @ psi0); out.append((energy(q) - E0, born0[sg != s0].sum())); p = q
    return np.array(out), flips_by_noise
print('[6x] stored loop, start = GS sign x |psi0| e^{0.4 n}: rounds 1..80, (E - E0, wrong-sign Born weight) every 5 rounds')
for ea, er in ((0.01, 0.0), (0.03, 0.0), (0.0, 0.1), (0.0, 0.03)):
    o, fn = loop(base, 80, ea, er, 2)
    def stop(col):
        f = o[-20:, col].mean(); sd = o[-20:, col].std(); return int(np.argmax(np.abs(o[:, col] - f) <= max(0.1 * abs(f), 2 * sd))) + 1
    fl = born0[a0 < ea / np.sqrt(D)].sum() if ea else 0.0
    print(f'   abs {ea:g} rel {er:g}: ' + ' '.join(f'{o[i, 0]:.1e}/{o[i, 1]:.1e}' for i in range(0, 80, 5)))
    print(f'      plateau reached (within 10% or 2 sd of last-20 mean): energy at round {stop(0)}, sign at round {stop(1)}; sign plateau {o[-20:, 1].mean():.2e}; Born weight with |psi0| < floor {fl:.2e}; sign changes caused by the copy alone {fn}')
o, fn = loop(s0 * a0, 30, 0.0, 0.1, 3)
print(f'[6x] broken/control: start = exact GS, rel copy error 0.1: wrong-sign Born after 30 rounds {o[-1, 1]:.2e}, E - E0 {o[-1, 0]:.2e}')
o, fn = loop(s0 * a0, 30, 0.0, 0.1, 3, step=False)
print(f'[6x] control without the step (copy only, rel 0.1): wrong-sign Born {o[-1, 1]:.2e}, sign changes by copy {fn}')
