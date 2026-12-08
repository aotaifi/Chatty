#!/usr/bin/env python3
"""Adversarial check of (Q1) the 2k x 2k minor formula for psi(x')/psi(x) of a
pair-product (geminal) state psi(x) = det f(u_a, d_b), and (Q2) whether the fully
connected three-bond part of the three-exchange path sum is a bond 'triangle' trace.

Conventions (derived independently, see report):
  psiA(x) = s(x) det F_sorted(x), s(x) = sign of the shuffle taking the site-ordered
            fermion string to (ups sorted, downs sorted): the projected pair state in the
            spin basis, for which S+_i S-_j has matrix element +1 (in-place replacement).
  psiB(x) = det F_sorted(x) (no shuffle sign): a different state; used as a trap.
  G = F^{-1};  rows of M are down sites b of x, columns up sites a of x:
    R_ba = G_ba
    X_bs = sum_a G_ba f(u_a, s)              (s an up site of x)
    W_ta = sum_b f(t, d_b) G_ba              (t a down site of x)
    Q_ts = f(t,s) - sum_ab f(t,d_b) G_ba f(u_a,s)
  M = [[R, -X], [W, Q]]  (2n x 2n).
  Claim: psiA(x')/psiA(x) = (-1)^k det M[(B,B),(A,A)], k = |A|, A = net up->down sites, B = net down->up
  sites (same order in both blocks); depends only on the net flip sets.
"""
import itertools, sys
import numpy as np

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
L = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N = L * L
def site(x, y): return (x % L) + L * (y % L)
bonds = set()
for y in range(L):
    for x in range(L):
        s = site(x, y)
        for dx, dy in [(1, 0), (0, 1), (1, 1), (1, -1)]:          # J1 and J2
            t = site(x + dx, y + dy)
            bonds.add((min(s, t), max(s, t)))
bonds = sorted(bonds)
g = rng.normal(size=(L, L))
if len(sys.argv) > 3 and sys.argv[3] == 'rvb':
    # RVB-like: opposite-sublattice pairs dominate, Marshall-type sign, decaying; small same-sublattice noise
    for dx in range(L):
        for dy in range(L):
            rx, ry = min(dx, L - dx), min(dy, L - dy)
            g[dx, dy] = ((-1) ** (dy % 2) * np.exp(-0.7 * (rx + ry)) if (dx + dy) % 2 else 0.0) + 0.05 * rng.normal()
def f(r, rp):
    return g[(r % L - rp % L) % L, (r // L - rp // L) % L]
fmat = np.array([[f(r, rp) for rp in range(N)] for r in range(N)])

def shuffle_sign(spins):
    # site-ordered string -> ups first: count (down site p, up site q) pairs with p<q
    inv, ndown = 0, 0
    for s in spins:
        if s == 1: inv += ndown
        else: ndown += 1
    return -1 if inv % 2 else 1
def psiA(spins):
    U = np.flatnonzero(spins == 1); D = np.flatnonzero(spins == 0)
    return shuffle_sign(spins) * np.linalg.det(fmat[np.ix_(U, D)])
def psiB(spins):
    U = np.flatnonzero(spins == 1); D = np.flatnonzero(spins == 0)
    return np.linalg.det(fmat[np.ix_(U, D)])

class Mx:
    def __init__(self, spins, qsign=1.0):
        self.U = np.flatnonzero(spins == 1); self.D = np.flatnonzero(spins == 0)
        F = fmat[np.ix_(self.U, self.D)]; G = np.linalg.inv(F)        # G[b,a]
        fDU = fmat[np.ix_(self.D, self.U)]  # f(t, s)?? careful: rows t (down sites), cols s(up sites)
        fUU = fmat[np.ix_(self.U, self.U)]  # f(u_a, s)
        fDD = fmat[np.ix_(self.D, self.D)]  # f(t, d_b)
        R = G
        X = G @ fUU                          # X[b,s]
        W = fDD @ G                          # W[t,a]
        Q = fDU - fDD @ G @ fUU              # Q[t,s]
        self.M = np.block([[R, -X], [W, qsign * Q]])
        self.n = len(self.U)
        self.ui = {s: k for k, s in enumerate(self.U)}; self.di = {s: k for k, s in enumerate(self.D)}
    def ratio(self, Aset, Bset, reverse_block2=False):
        A = list(Aset); B = list(Bset)
        if len(A) == 0: return 1.0
        rows = [self.di[b] for b in B]; cols = [self.ui[a] for a in A]
        r2 = rows[::-1] if reverse_block2 else rows
        rr = rows + [self.n + r for r in r2]; cc = cols + [self.n + c for c in cols]
        return np.linalg.det(self.M[np.ix_(rr, cc)])

def exch(spins, b):
    i, j = b
    if spins[i] == spins[j]: return None
    s2 = spins.copy(); s2[i], s2[j] = s2[j], s2[i]; return s2
def netsets(x, xp):
    return sorted(np.flatnonzero((x == 1) & (xp == 0))), sorted(np.flatnonzero((x == 0) & (xp == 1)))

def rel(a, b): return abs(a - b) / max(abs(b), 1e-300)

x = np.array([1] * (N // 2) + [0] * (N // 2)); rng.shuffle(x)
px = psiA(x); pxB = psiB(x)
Mg = Mx(x); Mq = Mx(x, qsign=-1.0)
print(f"L={L} N={N} bonds={len(bonds)} cond(F)={np.linalg.cond(fmat[np.ix_(np.flatnonzero(x==1),np.flatnonzero(x==0))]):.2e}")

# ---------------- Q1: all m-exchange paths, m = 1, 2, 3 (paths subsampled for m=3 on L>4)
stats = {}
def upd(key, v):
    stats[key] = max(stats.get(key, 0.0), v)
def paths(m, cap):
    out = []
    def rec(s, seq):
        if len(seq) == m: out.append((s, tuple(seq))); return
        for b in bonds:
            s2 = exch(s, b)
            if s2 is not None: rec(s2, seq + [b])
    if m < 3 or cap is None:
        rec(x, []); return out
    # m = 3: random sample of paths plus all site-sharing ones from a random subset
    for _ in range(cap):
        s, seq = x, []
        for _k in range(3):
            ab = [b for b in bonds if s[b[0]] != s[b[1]]]
            b = ab[rng.integers(len(ab))]; seq.append(b); s = exch(s, b)
        out.append((s, tuple(seq)))
    return out

for m in (1, 2, 3):
    P = paths(m, None if L == 4 and m < 3 else 4000)
    if m == 3 and L == 4: P = paths(3, 20000)
    cnt = {}
    for xp, seq in P:
        A, B = netsets(x, xp); k = len(A)
        sites = [s for b in seq for s in b]
        kind = ('repeat' if len(set(seq)) < m else ('share' if len(set(sites)) < 2 * m else 'disjoint'))
        cnt[kind] = cnt.get(kind, 0) + 1
        brute = psiA(xp) / px
        sg = (-1) ** k        # fermionic sign: S+_i S-_j = - c+_{i up} c_{j up} c+_{j dn} c_{i dn}
        upd(f"m{m} {kind} correct (-1)^k minor", rel(sg * Mg.ratio(A, B), brute))
        upd(f"m{m} {kind} BROKEN no (-1)^k", rel(Mg.ratio(A, B), brute))
        if kind == 'disjoint':   # pure linear algebra: minor == in-place row+column replaced det ratio
            Ul = list(Mg.U); Dl = list(Mg.D)
            for b in seq:
                i, j = (b if x[b[0]] == 1 else b[::-1]); Ul[Ul.index(i)] = j; Dl[Dl.index(j)] = i
            inpl = np.linalg.det(fmat[np.ix_(Ul, Dl)]) / np.linalg.det(fmat[np.ix_(Mg.U, Mg.D)])
            upd(f"m{m} {kind} minor == in-place det ratio", rel(Mg.ratio(A, B), inpl))
        # broken 1: Q sign flipped
        upd(f"m{m} {kind} BROKEN qsign", rel(sg * Mq.ratio(A, B), brute))
        # broken 2: psi without the shuffle sign (sorted det) vs minor
        upd(f"m{m} {kind} BROKEN psiB(sorted det)", rel(sg * Mg.ratio(A, B), psiB(xp) / pxB))
        # broken 3: block-2 rows in reversed order
        if k >= 2: upd(f"m{m} {kind} BROKEN block2-order", rel(sg * Mg.ratio(A, B, reverse_block2=True), brute))
        # broken 4: ignore site sharing / undoing: 2m x 2m minor from the bond list as oriented
        # at x (only defined if every bond is antiparallel in x and sites are distinct)
        if kind != 'disjoint':
            oriented = [(b[0], b[1]) if x[b[0]] == 1 else (b[1], b[0]) for b in seq]
            if all(x[i] == 1 and x[j] == 0 for i, j in oriented):
                Aa = [i for i, j in oriented]; Bb = [j for i, j in oriented]
                upd(f"m{m} {kind} BROKEN naive-2m-minor", rel((-1) ** len(Aa) * Mg.ratio(Aa, Bb), brute))
    print(f"m={m}: {len(P)} paths, kinds {cnt}")
print("Q1 max relative deviations:")
for kk in sorted(stats): print(f"  {kk:45s} {stats[kk]:.3e}")
