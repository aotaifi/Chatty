#!/usr/bin/env python3
"""Q2: is the fully connected ('fully crossed') three-bond part of the three-exchange
path sum a bond-indexed triangle trace?  Uses the conventions of
geminal_minor_adversarial.py (psiA, M = [[R,-X],[W,Q]], physical ratio = (-1)^k minor).

For three site-disjoint bonds l=(i_l up, j_l down) in x, order rows (j_1,j_1',j_2,...),
cols (i_1,i_1',...): 2x2 blocks M_lm = [[R_{j_l i_m}, -X_{j_l i_m}], [W_{j_l i_m}, Q_{j_l i_m}]].
rho_l = -det M_ll (single-exchange ratio), K_lm = M_ll^{-1} M_lm (l != m), K_ll = 0.
ratio(123) = rho1 rho2 rho3 det(I + K)   [exact]
c_lm  = ratio(lm)/(rho_l rho_m) - 1 = det(I - K_lm K_ml) - 1
c_123 = ratio(123)/(rho1 rho2 rho3) - 1 - c12 - c13 - c23     (connected 3-bond cumulant)
Candidates for c_123:
  tri2  = tr(K12 K23 K31) + tr(K13 K32 K21)                  (2x2-block triangle)
  tri1  = scalar triangle with k_lm = (K_lm)_{00} = G_{j_l i_m}/G_{j_l i_l}-type entry only
  full  = tri2 + chain terms (exact expansion of det(I+K) restricted to connected terms)
"""
import sys, itertools
import numpy as np
sys.argv = [sys.argv[0]] + (sys.argv[1:] or ['4', '7'])
src = open(__file__.replace('geminal_triangle_adversarial.py', 'geminal_minor_adversarial.py')).read()
exec(src.split('# ---------------- Q1')[0])

ab = [b if x[b[0]] == 1 else (b[1], b[0]) for b in bonds if x[b[0]] != x[b[1]]]   # (up, down) at x
nb = len(ab)
n = Mg.n
def blk(l, m):
    j = Mg.di[ab[l][1]]; i = Mg.ui[ab[m][0]]
    return Mg.M[np.ix_([j, n + j], [i, n + i])]
Mb = [[blk(l, m) for m in range(nb)] for l in range(nb)]
rho = np.array([-np.linalg.det(Mb[l][l]) for l in range(nb)])
K = [[(np.linalg.solve(Mb[l][l], Mb[l][m]) if l != m else np.zeros((2, 2))) for m in range(nb)] for l in range(nb)]
def disjoint(*ls):
    s = [v for l in ls for v in ab[l]]; return len(set(s)) == len(s)
def ratio_brute(ls):
    xp = x
    for l in ls: xp = exch(xp, ab[l])
    return psiA(xp) / px

# --- per-triple identity checks on disjoint triples
dev = {}
def upd(k, v): dev[k] = max(dev.get(k, 0.0), v)
S_c123 = S_tri2 = S_tri1 = S_tri2_all = 0.0
ntr = 0
for l1, l2, l3 in itertools.combinations(range(nb), 3):
    T = np.trace(K[l1][l2] @ K[l2][l3] @ K[l3][l1]) + np.trace(K[l1][l3] @ K[l3][l2] @ K[l2][l1])
    S_tri2_all += 6 * rho[l1] * rho[l2] * rho[l3] * T / 2 * 1.0   # ordered-triple sum of 2*tr(KKK) incl. shared-site triples
    if not disjoint(l1, l2, l3): continue
    ntr += 1
    r = rho[l1] * rho[l2] * rho[l3]
    R123 = ratio_brute((l1, l2, l3))
    c = {}
    for a, b in [(l1, l2), (l1, l3), (l2, l3)]:
        c[(a, b)] = ratio_brute((a, b)) / (rho[a] * rho[b]) - 1
        upd("pair: c_lm == det(I-K_lm K_ml)-1", abs(c[(a, b)] - (np.linalg.det(np.eye(2) - K[a][b] @ K[b][a]) - 1)) / (abs(c[(a, b)]) + 1e-12))
    c123 = R123 / r - 1 - sum(c.values())
    Kb = np.block([[K[a][b] for b in (l1, l2, l3)] for a in (l1, l2, l3)])
    upd("ratio(123) == rho^3 det(I+K)", abs(R123 - r * np.linalg.det(np.eye(6) + Kb)) / abs(R123))
    # order-by-order in K: c123(t) for K -> tK is a polynomial of degree 6; its t^3 coefficient vs tri2
    ts = np.arange(1, 8) * 0.5
    def c_of(t):
        Kt = t * Kb; d3 = np.linalg.det(np.eye(6) + Kt)
        dp = lambda p, q: np.linalg.det(np.eye(4) + Kt[np.ix_(p + q, p + q)]) - 1
        return d3 - 1 - dp([0, 1], [2, 3]) - dp([0, 1], [4, 5]) - dp([2, 3], [4, 5])
    coef = np.polyfit(ts, [c_of(t) for t in ts], 6)[::-1]
    upd("t^3 coefficient of c123 == tri2", abs(coef[3] - T) / abs(T))
    upd("t^0..t^2 coefficients of c123 == 0 (abs)", np.max(np.abs(coef[:3])))
    upd("|t^4..t^6 part| / |c123|", abs(c123 - T) / abs(c123))
    k1 = lambda a, b: K[a][b][0, 0]
    t1 = k1(l1, l2) * k1(l2, l3) * k1(l3, l1) + k1(l1, l3) * k1(l3, l2) * k1(l2, l1)
    upd("c123 vs tri2 (2x2-block triangle), rel to |c123|", abs(c123 - T) / abs(c123))
    upd("c123 vs tri1 (scalar triangle), rel to |c123|", abs(c123 - t1) / abs(c123))
    S_c123 += 6 * r * c123; S_tri2 += 6 * r * T / 1.0; S_tri1 += 6 * r * t1
print(f"bonds antiparallel at x: {nb}; disjoint unordered triples: {ntr}")
for k in sorted(dev): print(f"  {k:55s} max dev {dev[k]:.3e}")
print(f"ordered-path sums over disjoint triples (each x J^3/8 omitted):")
print(f"  brute fully-connected  sum rho^3 c123      = {S_c123:+.6e}")
print(f"  2x2-block triangle     sum rho^3 (T+T')    = {S_tri2:+.6e}   rel dev {abs(S_tri2-S_c123)/abs(S_c123):.3e}")
print(f"  scalar triangle                            = {S_tri1:+.6e}   rel dev {abs(S_tri1-S_c123)/abs(S_c123):.3e}")
print(f"  2x2 triangle over ALL triples incl. shared = {S_tri2_all:+.6e}   rel dev {abs(S_tri2_all-S_c123)/abs(S_c123):.3e}")

# --- full three-exchange path sum by brute force, decomposed
tot = {'disjoint': 0.0, 'repeat': 0.0, 'share': 0.0}; npath = {'disjoint': 0, 'repeat': 0, 'share': 0}
def rec(s, seq):
    if len(seq) == 3:
        sites = [v for b in seq for v in b]
        kind = 'repeat' if len(set(seq)) < 3 else ('share' if len(set(sites)) < 6 else 'disjoint')
        tot[kind] += psiA(s) / px; npath[kind] += 1; return
    for b in bonds:
        s2 = exch(s, b)
        if s2 is not None: rec(s2, seq + [b])
if L == 4:
    rec(x, [])
    S3 = sum(tot.values())
    disc = sum(6 * rho[a] * rho[b] * rho[c] * (1 + ratio_brute((a, b)) / (rho[a] * rho[b]) - 1 + ratio_brute((a, c)) / (rho[a] * rho[c]) - 1 + ratio_brute((b, c)) / (rho[b] * rho[c]) - 1)
               for a, b, c in itertools.combinations(range(nb), 3) if disjoint(a, b, c))
    print(f"full path sum S3 = {S3:+.6e}; by kind {dict((k, f'{v:+.4e} ({npath[k]} paths)') for k, v in tot.items())}")
    print(f"  disjoint part = disconnected {disc:+.4e} + connected {S_c123:+.4e} (check {abs(disc+S_c123-tot['disjoint'])/abs(tot['disjoint']):.1e})")
    print(f"  connected/S3 = {S_c123/S3:+.3e};  shared-site+repeat / S3 = {(tot['share']+tot['repeat'])/S3:+.3e}")

# ---------------------------------------------------------------------------------------------
# Part 2 (written AFTER reading docs/theory/2026-11-26_resting_energy.md item 34 + correction):
# the project's claim is NOT c123 = triangle; it is that the 'fully crossed' SUBSET of the
# permutation terms of the 6x6 minor (each ordered bond pair contributes exactly one entry, no
# entry inside a bond's own 2x2 block, 'K_3,3') equals (1/6) sum_slots Tr[(D P)^3] with
# P[(r_a,t_a),(r_b,t_b)][a,b] = M_{r_a,t_b}[j_a,i_b] M_{1-r_b,1-t_a}[j_b,i_a] masked to disjoint
# bonds, D = diag(g * (-1)^(r+t)).  Re-implemented here on the real M(x) of a lattice state,
# in the project's block layout Mp = [[R_p, X_p],[W_p, Q_p]] = [[myW, -myQ],[myR, myX]].
def parity(p):
    p = list(p); s = 1
    for k in range(len(p)):
        while p[k] != k:
            q = p[k]; p[k], p[q] = p[q], p[k]; s = -s
    return s
R_, X_, W_, Q_ = (Mg.M[:n, :n], -Mg.M[:n, n:], Mg.M[n:, :n], Mg.M[n:, n:])   # my R, X, W, Q
Mt = np.array([[W_, -Q_], [R_, X_]])          # project layout: Mt[s,t][j,i]
Ib = np.array([Mg.ui[b[0]] for b in ab]); Jb = np.array([Mg.di[b[1]] for b in ab])
idx = [(a, s) for s in (0, 1) for a in range(3)]
crossed = []
for p in itertools.permutations(range(6)):
    if all(sorted(idx[p[r]][0] for r in range(6) if idx[r][0] == a) == sorted({0, 1, 2} - {a}) for a in range(3)):
        crossed.append((p, parity(p)))
def k33_direct(tr):
    tot = 0.0
    for p, sg in crossed:
        v = sg
        for r in range(6):
            a, s = idx[r]; c, t = idx[p[r]]
            v *= Mt[s, t][Jb[tr[a]], Ib[tr[c]]]
        tot += v
    return tot
def minor_proj(tr):
    rows = [Jb[l] for l in tr]; cols = [Ib[l] for l in tr]
    Mfull = np.block([[Mt[0, 0], Mt[0, 1]], [Mt[1, 0], Mt[1, 1]]])
    return np.linalg.det(Mfull[np.ix_(rows + [n + r for r in rows], cols + [n + c for c in cols])])
gb = np.ones(nb)                                   # g_b = 1 (J/2 and its sign factored out)
mask_dis = np.array([[1.0 if (a != b and disjoint(a, b)) else 0.0 for b in range(nb)] for a in range(nb)])
mask_neq = np.array([[1.0 if a != b else 0.0 for b in range(nb)] for a in range(nb)])
def tri_formula(mask):
    P = np.zeros((4 * nb, 4 * nb))
    for ra in (0, 1):
        for ta in (0, 1):
            for rb in (0, 1):
                for tb in (0, 1):
                    P[(2*ra+ta)*nb:(2*ra+ta+1)*nb, (2*rb+tb)*nb:(2*rb+tb+1)*nb] = \
                        Mt[ra, tb][np.ix_(Jb, Ib)] * Mt[1-rb, 1-ta][np.ix_(Jb, Ib)].T * mask
    sgn = np.concatenate([np.full(nb, (-1.0) ** (ra + ta)) for ra in (0, 1) for ta in (0, 1)])
    D = np.diag(np.tile(gb, 4) * sgn)
    return np.trace(D @ P @ D @ P @ D @ P) / 6
direct = 0.0; conn_raw = 0.0; mdev = 0.0
trips = [t for t in itertools.combinations(range(nb), 3) if disjoint(*t)]
if L > 4: trips = [trips[i] for i in rng.choice(len(trips), 1500, replace=False)]
for tr in trips:
    direct += k33_direct(tr)
    r = -np.array([rho[l] for l in tr])            # project-layout single minors = in-place ratios = -rho
    R3 = minor_proj(tr)
    mdev = max(mdev, abs(R3 - (-ratio_brute(tr))) / abs(R3))   # project minor == in-place == -physical (k=3)
    R2 = lambda a, b: minor_proj((a, b)) if False else None
    # connected raw part in project layout: R3 - sum r_a R_bc + 2 r1 r2 r3, R_bc = in-place pair ratio = +physical (k=2)
    a, b, c = tr
    Rbc = ratio_brute((b, c)); Rac = ratio_brute((a, c)); Rab = ratio_brute((a, b))
    conn_raw += R3 - r[0] * Rbc - r[1] * Rac - r[2] * Rab + 2 * r[0] * r[1] * r[2]
print(f"PROJECT CLAIM (K33 subset == bond triangle), {len(trips)} disjoint triples{' (random subset)' if L > 4 else ''}:")
print(f"  project-layout 6x6 minor == -psiA ratio (fermion sign, k=3): max rel dev {mdev:.2e}")
print(f"  direct K33 subset sum  = {direct:+.10e}")
if L == 4:
    t_dis = tri_formula(mask_dis); t_neq = tri_formula(mask_neq)
    print(f"  bond triangle (disjoint mask) = {t_dis:+.10e}  rel dev {abs(t_dis-direct)/abs(direct):.2e}")
    print(f"  BROKEN: mask only a!=b (shared-site triples kept) = {t_neq:+.6e}  rel dev {abs(t_neq-direct)/abs(direct):.2e}")
    print(f"  K33 subset / full connected raw part (project layout) = {direct:+.4e} / {conn_raw:+.4e} = {direct/conn_raw:+.3f}")
