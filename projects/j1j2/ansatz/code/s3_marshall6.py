"""s3_marshall6.py OUTDIR [--sign marshall|psi0|plus] [--M 512 --burn 100 --blocks 400 --seed 1]: SIGNED-GRADER known case at 6x6 (STORAGE poor-start block, amendments 4/5).
The FN walker code the 8x8 grades use (gfmc_fn_lib.GFMC: rows -> rate / d_FN through GuideBase.finish, where sign-violating bonds enter d_FN) on the exact 6x6 guide psi = s(x) A(x),
A = |chi| (eb_tables.CHI0 = ln chi_0 per orbit, arm A1 of marshall_loop6.py), orbit lookup gfmc_aug.OrbitSign6.index (288 space-group images x spin flip, reps of psi0_6x6_table.npz).
  --sign marshall : s = (-1)^{n_up on sites x+y even}   -> must reproduce S163 / marshall_loop table.md A1 k=0: E_FN/site = -0.499166539 (N = 4643.11473e-6 above E0/site = -0.5038096539)
  --sign psi0     : s = sgn(psi0) per orbit              -> table.md reference E_FN[sgn(psi0) A] = E0/site + 1.609e-6 = -0.503808045
  --sign plus     : s = +1 (BROKEN: sign ignored)          -> must differ from both
Prints per-block E_mix/site to OUTDIR/E_mix.npy and 'MARSHALL6 sign ... E/site ... err ... (blocking) ref ... z ...'.  CPU, numpy only (lookup tables ~0.4 GB)."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--sign', default='marshall', choices=['marshall', 'psi0', 'plus']); ap.add_argument('--M', type=int, default=512)
ap.add_argument('--burn', type=int, default=100); ap.add_argument('--blocks', type=int, default=400); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--dtau', type=float, default=0.1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
import gfmc_aug as GA
from gfmc_fn_lib import GFMC, GuideBase
import eb_tables as EB
E0S = -0.5038096539; REF = {'marshall': -0.499166539, 'psi0': E0S + 1.609e-6, 'plus': None}
L = 6; N = 36
# 6x6 J1-J2 bonds (J2 = 0.5), periodic, site = x + 6 y: 72 J1 then 72 J2 (as pp2_lemma.lattice order; built here to stay numpy-only)
bi, bj, jb = [], [], []
for y in range(L):
    for x in range(L):
        s = x + L * y
        for dx, dy in ((1, 0), (0, 1)): bi.append(s); bj.append((x + dx) % L + L * ((y + dy) % L)); jb.append(1.0)
for y in range(L):
    for x in range(L):
        s = x + L * y
        for dx, dy in ((1, 1), (1, -1)): bi.append(s); bj.append((x + dx) % L + L * ((y + dy) % L)); jb.append(0.5)
MA = np.array([(x + y) % 2 == 0 for y in range(L) for x in range(L)])


class Table6(GuideBase):
    def __init__(self, sign):
        self.N, self.BI, self.BJ, self.JB = N, np.array(bi), np.array(bj), np.array(jb); self.NB = len(bi)
        self.orb = GA.OrbitSign6(np.ones(len(np.load(GA.REPS6)['reps'])), name='ones'); z = np.load(GA.REPS6)
        self.lnA = np.load(EB.CHI0).astype(np.float64); assert len(self.lnA) == len(self.orb.reps)
        self.spsi = np.where(np.asarray(z['amp']) > 0, 1.0, -1.0); self.sign = sign; self.n_rows = 0

    def s_of(self, X, idx):
        if self.sign == 'marshall': return 1.0 - 2.0 * ((np.sum((X > 0) & MA[None, :], 1)) % 2)
        if self.sign == 'psi0': return self.spsi[idx]
        return np.ones(len(X))

    def rows(self, X):
        self.n_rows += len(X); anti = X[:, self.BI] != X[:, self.BJ]; wi, b = np.nonzero(anti)
        Y = X[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[b]] = X[wi, self.BJ[b]]; Y[q, self.BJ[b]] = X[wi, self.BI[b]]
        ix = self.orb.index(X); iy = self.orb.index(Y)
        rr = self.s_of(Y, iy) * self.s_of(X, ix)[wi] * np.exp(self.lnA[iy] - self.lnA[ix][wi])
        return self.finish(X, anti, wi, b, rr)


g = Table6(a.sign); rng = np.random.default_rng(1000 + a.seed)
X0 = np.ones((a.M, N), np.int8)
for m in range(a.M): X0[m, rng.permutation(N)[:N // 2]] = -1
gf = GFMC(g, X0, a.dtau, a.seed); em = []; tb = time.time()
for b in range(a.burn + a.blocks):
    r = gf.block(); em.append(r['emix'] / N)
    if (b + 1) % 50 == 0: print(f'{time.strftime("%H:%M:%S")} PROGRESS block {b + 1}/{a.burn + a.blocks} E_mix/site {em[-1]:.6f} s/block {(time.time() - tb) / (b + 1):.2f}', flush=True)
em = np.array(em); np.save(f'{a.out}/E_mix_all.npy', em); x = em[a.burn:]; np.save(f'{a.out}/E_mix.npy', x)
errs = []; y = x.copy()                                            # blocking: error at each level, report the max over the last levels with >= 16 blocks
while len(y) >= 16: errs.append(float(np.std(y, ddof=1) / np.sqrt(len(y)))); y = 0.5 * (y[:len(y) // 2 * 2:2] + y[1:len(y) // 2 * 2:2])
err = max(errs[-3:]) if len(errs) >= 3 else errs[-1]; m = float(x.mean()); ref = REF[a.sign]
z = (m - ref) / err if ref is not None else None
res = dict(sign=a.sign, M=a.M, burn=a.burn, blocks=a.blocks, seed=a.seed, E_site=m, err=err, blocking=errs, ref=ref, z=z, z_vs_marshall=(m - REF['marshall']) / err, z_vs_psi0=(m - REF['psi0']) / err, wall_s=time.time() - T0)
json.dump(res, open(f'{a.out}/marshall6_{a.sign}_s{a.seed}.json', 'w'), indent=1)
print(f'MARSHALL6 sign {a.sign} seed {a.seed} E/site {m:.7f} err {err:.2e} (blocking, max of last 3 levels) ref {ref} z {z if z is None else round(z, 2)} z_vs_marshall {res["z_vs_marshall"]:.1f} z_vs_psi0 {res["z_vs_psi0"]:.1f} wall {res["wall_s"]:.0f}s', flush=True)
