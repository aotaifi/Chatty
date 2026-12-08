"""ppsum46_known.py OUT: known cases at 4x6 before the loop (output OUT/known.json, OUT/known.log; last line KNOWN PASS / KNOWN FAIL).
 (0) sector: lowest eigenvalue of H restricted to the ground state's sector = full-space E0 (to 1e-10 relative); reduced H symmetric.
 (1) finite-difference check of the fit gradient (random f, random sector target), max relative error < 1e-6.
 (2) FN with the exact ground state as guide = E0 to 1e-10 relative; BROKEN (violating terms not moved to the diagonal) must go below E0.
 (3) round 1 on the start: target = exact signed step with optimal a.  Bond classes = orbits of the 96 bonds under the 192-element group;
     T0 = 1 + (number of classes).  Warm start {f0} + {f0^b : one representative b per class} (f^b = rows AND columns of the bond's sites
     swapped) must keep the step to 1 - 1e-10 (residual^2 / |step|^2 < 1e-10) with c from least squares, no iteration.
     BROKEN: each class left out in turn (T0 - 1 terms) must keep < 1 - 1e-3; rows-only swap must fail too.
 (4) characters of the start = those of the ground state (all 192).
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ppsum46_lib as P, ppsum46_fit as F
OUT = sys.argv[1]
lf = open(os.path.join(OUT, 'known.log'), 'w')


def log(s):
    print(s, flush=True); lf.write(s + '\n'); lf.flush()


ok = True; rng = np.random.default_rng(5); res = {}
D, sec = P.load_or_make_sector(OUT, log=log)
E0 = D['E0_full']; CHI = np.array(D['chi'])
# (0)
es, gs = sec.ground_state()
res['sector'] = dict(M=sec.M, n_incompatible_orbits=sec.n_incompat_orbits, E0_full=E0, E0_sector=float(es), rel=float(abs(es - E0) / abs(E0)), H_asym=sec.H_asym)
log(f"(0) sector dim {sec.M} (incompatible orbits {sec.n_incompat_orbits}); E0/N full {E0/P.N:.12f} sector {es/P.N:.12f} rel diff {res['sector']['rel']:.1e}; H asym {sec.H_asym:.1e}")
ok &= res['sector']['rel'] < 1e-10 and sec.H_asym < 1e-12
# (1)
fs = rng.normal(size=(2, P.N, P.N)); t = rng.normal(size=sec.M); tt = t @ t
L, g = F.loss_grad(fs.ravel(), 2, t, sec, tt); worst = 0
for k in range(6):
    d = np.zeros_like(fs.ravel()); i = rng.integers(len(d))
    while (i % (P.N * P.N)) % (P.N + 1) == 0: i = rng.integers(len(d))   # diagonal entries never enter
    d[i] = 1e-6
    fd = (F.loss_grad(fs.ravel() + d, 2, t, sec, tt)[0] - F.loss_grad(fs.ravel() - d, 2, t, sec, tt)[0]) / 2e-6
    worst = max(worst, abs(fd - g[i]) / (abs(g).max()))
res['grad_fd_maxrel'] = float(worst)
log(f'(1) gradient vs finite differences: max rel err {worst:.1e}'); ok &= worst < 1e-6
# (2)
e_fn = sec.fixed_node(gs); e_br = sec.fixed_node(gs, broken=True)
res['FN_gs_rel'] = float(abs(e_fn - E0) / abs(E0)); res['FN_gs_broken_minus_E0'] = float(e_br - E0)
log(f'(2) FN(gs guide): rel diff to E0 {res["FN_gs_rel"]:.1e}; BROKEN FN - E0 = {e_br - E0:+.4f}'); ok &= res['FN_gs_rel'] < 1e-10 and e_br < E0 - 1e-3
# (3)
z = np.load(os.path.join(OUT, 'start.npz')); f0 = z['f']
psi0 = P.psi_f_full(f0); psi0 /= np.linalg.norm(psi0)
v0 = sec.from_full(psi0); res['start_sector_weight'] = float(v0 @ v0); v0 /= np.linalg.norm(v0)
tgt, a, e1 = sec.opt_step(v0); step2 = np.linalg.norm(tgt - v0) ** 2
reps, cls_of = P.bond_class_reps(); T0 = 1 + len(reps)
res['bond_classes'] = [dict(bond=(int(b[0]), int(b[1])), J=b[2], kind=['J1x', 'J1y', 'J2(1,1)', 'J2(1,-1)'][b[3]], orbit_size=b[4]) for b in reps]
res['T0'] = T0
log(f"(3) bond classes under the group: {[(c['kind'], c['orbit_size']) for c in res['bond_classes']]} -> T0 = {T0}")
warm = [f0] + [P.swap_f(f0, b[0], b[1]) for b in reps]
fit0, c, _ = F.evaluate(warm, tgt, sec); res0 = np.linalg.norm(fit0 - tgt) ** 2
res['round1'] = dict(a=float(a), E_start=sec.energy(v0), E1=float(e1), step2=float(step2), resid_over_step=float(res0 / step2), keep=float(1 - res0 / step2))
log(f"    round 1: a {a:+.4f}, E/N {sec.energy(v0)/P.N:.8f} -> {e1/P.N:.8f}; T0 = {T0} terms: kept share 1 - {res0/step2:.1e}")
ok &= res0 / step2 < 1e-10
res['broken'] = {}
for k in range(len(reps)):
    w = [f0] + [P.swap_f(f0, b[0], b[1]) for j, b in enumerate(reps) if j != k]
    fb, _, _ = F.evaluate(w, tgt, sec); kb = 1 - np.linalg.norm(fb - tgt) ** 2 / step2
    res['broken'][f'without_{res["bond_classes"][k]["kind"]}'] = float(kb)
    log(f"    BROKEN without class {res['bond_classes'][k]['kind']} ({T0-1} terms): kept share {kb:.6f}"); ok &= kb < 1 - 1e-3
w = [f0] + [P.swap_f(f0, b[0], b[1], rows_only=True) for b in reps]
fb, _, _ = F.evaluate(w, tgt, sec); kb = 1 - np.linalg.norm(fb - tgt) ** 2 / step2
res['broken']['rows_only'] = float(kb); log(f"    BROKEN rows-only swap ({T0} terms): kept share {kb:.6f}"); ok &= kb < 1 - 1e-3
# (4)
ch = P.characters_full(psi0)
res['start_chars_maxdev'] = float(np.abs(ch - CHI).max())
log(f'(4) characters of the start vs ground state: max dev {res["start_chars_maxdev"]:.1e} (sector weight of psi_f0 {res["start_sector_weight"]:.12f})')
ok &= res['start_chars_maxdev'] < 1e-8
res['pass'] = bool(ok)
json.dump(res, open(os.path.join(OUT, 'known.json'), 'w'), indent=1)
log('KNOWN PASS' if ok else 'KNOWN FAIL')
