"""known_pp.py: known case for the pair-product table (pp6_exact). Run with the jax venv python (pp2_lemma's 576-image lattice).
(1) production table code (pp6lib.psi_block: 8 point ops, summed flip parity, x 36) against the DIRECT full projection
    sum_{576 images} par det f[Up, Dn] (arch_sym6/sym6np.b_general with pp2_lemma 'full' images, no translation shortcut) on 200 random
    sector representatives, for each boundary choice, random theta. PASS: max rel. deviation < 1e-10.
    Broken versions that must fail (> 1e-3): (a) the boundary fold sign dropped (f built with |sign|) for bc != pp;
    (c) spin-flip images omitted (all bc); (b) the transposed pairing f^T: for a singlet f = f^T it is the SAME function, so it is reported, not used as the broken case.
(2) pa vs ap: the projected state of f_pa equals that of the rotated pairing f_pa[c4, c4] (an ap pairing), up to a global sign
    (the C4 rotation maps x-boundaries to y-boundaries; the projection sums over C4): checked on the same 200 configurations.
usage: python known_pp.py OUT.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp6lib as L

OUT = sys.argv[1]; T0 = time.time()
z = np.load(L.TAB); reps = z['reps']
rng = np.random.default_rng(20261208); idx = np.sort(rng.choice(len(reps), 200, replace=False)); codes = reps[idx]
res = dict(n_configs=200, seed=20261208)
for bc in ('pp', 'pa', 'aa'):
    A, disp, cls, sg = L.basis(L.BCS[bc]); P = A.shape[1]
    th = rng.standard_normal(P); f = L.f_of(th, A)
    tab = L.psi_block(L.sigma_of(codes), f)
    direct = L.P6.b_general(codes, f, nproc=4)
    assert np.abs(direct.imag).max() == 0 or np.abs(direct.imag).max() < 1e-12 * np.abs(direct).max()
    direct = direct.real
    rel = float(np.abs(tab - direct).max() / np.abs(direct).max())
    r = dict(P=P, rel_table_vs_direct=rel, pass_=rel < 1e-10, frac_zero_direct=float(np.mean(np.abs(direct) < 1e-12 * np.abs(direct).max())))
    rel_T = float(np.abs(L.psi_block(L.sigma_of(codes), f.T.copy()) - direct).max() / np.abs(direct).max())
    r['transposed_rel'] = rel_T
    Uo, Do, par = L._img(L.sigma_of(codes))                 # broken (all bc): spin-flip images omitted (8 point-op images only)
    bn = 36.0 * (par[:, :8] * np.linalg.det(f[Uo[:, :8, :, None], Do[:, :8, None, :]])).sum(1)
    r['broken_noflip_rel'] = float(np.abs(bn - direct).max() / np.abs(direct).max())
    if bc != 'pp':
        fb = (np.abs(A) @ th).reshape(36, 36)              # fold sign dropped
        rb = float(np.abs(L.psi_block(L.sigma_of(codes), fb) - direct).max() / np.abs(direct).max())
        r['broken_foldsign_dropped_rel'] = rb; r['broken_fails'] = rb > 1e-3
    if bc == 'pa':
        # c4 permutation: vmc6 PG order k=0..3 rotations x refl; PG[2] = c4^1 without reflection
        p = L.V.PG[2]; f_ap = f[np.ix_(p, p)]
        A2, _, _, _ = L.basis(L.BCS['ap'])
        resid = np.linalg.lstsq(A2, f_ap.ravel(), rcond=None)
        in_ap = float(np.abs(A2 @ resid[0] - f_ap.ravel()).max())
        d_ap = L.P6.b_general(codes, f_ap, nproc=4).real
        s = np.sign(np.dot(d_ap, direct))
        r['pa_vs_ap'] = dict(rotated_is_ap_pairing_resid=in_ap, rel=float(np.abs(s * d_ap - direct).max() / np.abs(direct).max()), global_sign=float(s))
    res[bc] = r
    print(f'PROGRESS known_pp {bc} {r} {time.time() - T0:.0f}s', flush=True)
res['PASS'] = bool(all(res[b]['pass_'] for b in ('pp', 'pa', 'aa')) and all(res[b]['broken_fails'] for b in ('pa', 'aa'))
                   and all(res[b]['broken_noflip_rel'] > 1e-3 for b in ('pp', 'pa', 'aa'))
                   and res['pa']['pa_vs_ap']['rel'] < 1e-10 and res['pa']['pa_vs_ap']['rotated_is_ap_pairing_resid'] < 1e-12)
res['sec'] = time.time() - T0
json.dump(res, open(OUT, 'w'), indent=1, default=float)
print('KNOWN_PP', 'PASS' if res['PASS'] else 'FAIL', flush=True)
