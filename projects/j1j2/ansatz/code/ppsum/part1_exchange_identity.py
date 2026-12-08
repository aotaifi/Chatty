"""part1_exchange_identity.py: brute-force review (all 12,870 configurations) of
 (a) P_b psi_f = -psi_{f^b}, f^b = Pi_b f Pi_b (rows AND columns of sites i, j swapped), P_b the spin swap (S_i.S_j = P_b/2 - 1/4);
     random full f, random symmetric f, every J1 and J2 bond; split into parallel / antiparallel configurations at the bond.
     BROKEN: + sign; rows-only swap.
 (b) one exact signed round on a symmetric pair product = c0 psi_f + c1 S[psi_{f^b1}] + c2 S[psi_{f^b2}] (vector difference norm, optimal a),
     and which symmetry of f it needs (translation-only counter-example).
Output: stdout and <out>/part1.json."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppsum_lib as P
OUT = sys.argv[1] if len(sys.argv) > 1 else '/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x4'
rng = np.random.default_rng(12)
res = {}

# ---------------- (a) ----------------
fr = rng.normal(size=(16, 16)); fs = fr + fr.T
worst = {}
for name, f in (('random', fr), ('symmetric', fs)):
    psi = P.psi_f(f); sc = np.abs(psi).max()
    e = dict(minus=0., plus=0., rows_only=0., minus_par=0., minus_anti=0.)
    for (a, b, J) in P.BONDS:
        C = P.swap_perm_conf(a, b); Ppsi = psi[C]
        pb = P.psi_f(P.swap_f(f, a, b)); pr = P.psi_f(P.swap_f(f, a, b, rows_only=True))
        par = P.bits(P.MASK, a) == P.bits(P.MASK, b)
        d = np.abs(Ppsi + pb) / sc
        e['minus'] = max(e['minus'], d.max()); e['minus_par'] = max(e['minus_par'], d[par].max()); e['minus_anti'] = max(e['minus_anti'], d[~par].max())
        e['plus'] = max(e['plus'], (np.abs(Ppsi - pb) / sc).max())
        e['rows_only'] = max(e['rows_only'], min(np.abs(Ppsi + pr).max(), np.abs(Ppsi - pr).max()) / sc)
    worst[name] = e
    print(f"(a) {name:9s} f, 64 bonds (32 J1 + 32 J2): max|P_b psi_f + psi_f^b|/max|psi| = {e['minus']:.1e} (parallel at bond {e['minus_par']:.1e}, antiparallel {e['minus_anti']:.1e});"
          f" BROKEN '+' {e['plus']:.2f}; BROKEN rows-only (best sign) {e['rows_only']:.2f}")
res['a'] = worst

# H psi_f identity as a consequence
f = fs; psi = P.psi_f(f)
rhs = -sum(J for *_, J in P.BONDS) / 4 * psi
for a, b, J in P.BONDS:
    rhs -= J / 2 * P.psi_f(P.swap_f(f, a, b))
eH = np.abs(P.H @ psi - rhs).max() / np.abs(P.H @ psi).max()
print(f"(a') H psi_f = -(sum J/4) psi_f - sum_b (J_b/2) psi_(f^b): rel max err {eH:.1e}")
res['a_H'] = eH

# ---------------- (b) ----------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pp8_pure")); import pp8_tinv as TV   # L-generic builder, used at L = 4


def three_term_residual(f, chi, which_S='full'):
    """exact round on v0 = psi_f; least-squares residual of the target in span{S[psi_f], S[psi_f^b1], S[psi_f^b2]} (full S)
    and in the 5-term translation-only span."""
    v0 = P.psi_f(f)
    tgt, a, e1 = P.opt_step(v0)
    tgt = tgt * np.linalg.norm(v0)   # same normalisation as v0
    b1 = P.B1[0]; b2 = P.B2[0]
    cols3 = [P.S(v0, chi), P.S(P.psi_f(P.swap_f(f, *b1)), chi), P.S(P.psi_f(P.swap_f(f, *b2)), chi)]
    cols3_raw = [v0, P.S(P.psi_f(P.swap_f(f, *b1)), chi), P.S(P.psi_f(P.swap_f(f, *b2)), chi)]
    # translation-only sums over the 4 bond orbits: x, y (J1), diag, antidiag (J2)
    tr = [k for k in range(P.NG) if k % 8 == 0]       # identity point-group element times the 16 translations
    def ST(v):
        out = np.zeros_like(v)
        for k in tr: out += chi[k] * v[P.CPERM[k]]
        return out
    reps = [P.B1[0], P.B1[1], P.B2[0], P.B2[1]]
    cols5 = [v0] + [ST(P.psi_f(P.swap_f(f, *b))) for b in reps]
    out = {}
    for nm, cols in (('3_fullS', cols3), ('3_fullS_rawc0', cols3_raw), ('5_transS', cols5)):
        M = np.array(cols).T
        c, *_ = np.linalg.lstsq(M, tgt, rcond=None)
        out[nm] = float(np.linalg.norm(M @ c - tgt) / np.linalg.norm(tgt - v0))   # relative to the step's own size
    out['a'] = float(a); out['E1'] = float(e1); out['E0'] = float(P.energy(v0))
    return out


chi = np.ones(P.NG)   # the ground state's characters (all +1, measured in the library smoke test and below)
E0, gs = P.ground_state(); chi_gs = P.characters(gs); assert np.allclose(chi_gs, 1)
res['b'] = {}
for bc in ((1, 1), (-1, -1), (1, -1)):
    A, disp = TV.build(4, bc)
    for label, sym in (('C4v-symmetric g', True), ('translation-only g', False)):
        th = rng.normal(size=A.shape[1])
        f = (A @ th).reshape(16, 16)
        if sym:   # project onto R f R^T = f for the 8 point-group ops at site 0 (s-wave-like channel)
            f = sum(f[np.ix_(np.argsort(p), np.argsort(p))] for p in P.GPERM[:8]) / 8
        v0 = P.psi_f(f)
        if np.linalg.norm(v0) < 1e-10 * np.abs(f).max() ** 8: print('zero state', bc, label); continue
        ch = P.characters(v0)
        r = three_term_residual(f, chi)
        key = f'bc{bc} {label}'
        r['chars_of_psi_f'] = [float(ch.min()), float(ch.max())]
        res['b'][key] = r
        print(f"(b) bc {bc} {label:18s}: chars of psi_f in [{ch.min():+.3f},{ch.max():+.3f}]  a {r['a']:+.4f}  E {r['E0']/16:.5f}->{r['E1']/16:.5f}"
              f"  resid/|step|: 3 terms full S {r['3_fullS']:.1e} (c0 psi_f raw {r['3_fullS_rawc0']:.1e}), 5 terms translation S {r['5_transS']:.1e}")
json.dump(res, open(os.path.join(OUT, 'part1.json'), 'w'), indent=1)
