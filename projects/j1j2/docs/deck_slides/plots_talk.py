"""Talk figures (results angle, 2026-12-08), all energies as relative error.

Every number is copied from the file named beside it (re-read 2026-12-08). Output: PNG + PDF in the directory
given as argv[1].
"""
import sys
import numpy as np
sys.path.insert(0, "/project/theorie/a/A.Otaifi/tools")
import paperstyle as ps
import matplotlib.pyplot as plt

out = sys.argv[1]
ps.apply()
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8})

# ---------------------------------------------------------------- 6x6, exact tables
E0 = 18.137147540071613 / 36  # |E0| per site, exact 6x6
# per site above E0, augmented guide; docs/reports/2026-10-31_label_free_loop_6x6.md table (rounds 1-4),
# TRIED_IDEAS P22 (two PP round 5, 3.26-3.29), P24 (round 6 2.814), P31 (three PP round 6 2.546),
# one-PP control round 5 4.13/4.15 (PLAN.md; deck r6x6 notes)
one_pp = {1: 6.069, 2: 5.290, 3: 4.644, 4: 4.367, 5: 4.14}
two_pp = {4: 4.367, 5: 3.275, 6: 2.814}
three_pp = {5: 3.275, 6: 2.546}
r_one = {2: 0.145, 3: 0.178, 4: 0.043, 5: 0.046}
r_two = {5: 0.493, 6: 0.25}
r_three = {6: 0.4886}
lanczos = 5.574   # same base, one Lanczos step + FN (PLAN.md l.81, report above)
cnnmps = 2.28     # arXiv:2603.14425

fig, (ax, bx) = ps.panels(2, width=7.0, height=2.6, wspace=0.3)
for i, (d, lab) in enumerate([(one_pp, r"one PP"), (two_pp, r"two PP"), (three_pp, r"three PP")]):
    k = sorted(d); ps.series(ax, k, [d[j] / E0 for j in k], None, i, label=lab)
ax.axhline(lanczos / E0, color=ps.GRAY, ls="--", lw=0.7)
ax.axhline(cnnmps / E0, color=ps.GRAY, ls=":", lw=0.7)
ax.text(2.6, lanczos / E0 * 1.03, "network + one Lanczos step", fontsize=7, color="0.35", va="bottom")
ax.text(2.6, cnnmps / E0 * 1.03, "best published network", fontsize=7, color="0.35", va="bottom")
ax.set_xlabel("round"); ax.set_ylabel(r"$\Delta E/|E_0|\;(10^{-6})$")
ax.set_xticks(range(1, 7)); ax.set_ylim(3.5, 14)
for i, (d, lab) in enumerate([(r_one, None), (r_two, None), (r_three, None)]):
    k = sorted(d); ps.series(bx, k, [d[j] for j in k], None, i, line=len(k) > 1)
bx.set_xlabel("round"); bx.set_ylabel(r"stored share $r$"); bx.set_xticks(range(1, 7)); bx.set_ylim(0, 0.6)
bx.set_xlim(1.5, 6.5)
ps.legend_top(fig, ax, ncol=3)
ps.tag(ax, "a"); ps.tag(bx, "b")
ps.save(fig, f"{out}/t6_rounds.pdf")

# ---------------------------------------------------------------- 6x6 sign change, exact rounds
# runs/j1j2/consol_6x6/cycle1/result.json, N (graded with a Lanczos step) per round, per site above E0
A = [0.9509, 0.6026, 0.4522, 0.3734]   # sign changed once at the start
B = [1.3748, 1.0977, 1.0213, 0.9580]   # same start, sign kept
C = [2.1611, 1.8603, 1.7285, 1.6396]   # random flips of the same count (broken control)
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for i, (y, lab) in enumerate([(A, "sign changed"), (B, "sign kept"), (C, "random flips")]):
    ps.series(ax, range(4), [v / E0 for v in y], None, i, label=lab)
ax.set_xlabel("round"); ax.set_ylabel(r"$\Delta E/|E_0|\;(10^{-6})$"); ax.set_xticks(range(4)); ax.set_ylim(0, 4.6)
ps.legend_top(fig, ax, ncol=3)
ps.save(fig, f"{out}/t6_sign.pdf")

# ---------------------------------------------------------------- 8x8, reference K
K = 0.4989409   # trained network + one Lanczos step + FN, runs/j1j2/r8x8_stage1 (PLAN.md 'K (baseline')
rel = lambda e: (e + K) / K if e < 0 else None  # noqa: E731
def r8(e): return (e + K) / K  # e negative per-site energy
P0_M1 = -0.4987565  # trained network, FN alone; results/m1_8x8/analysis_final.json p0

# bad sign, good amplitude: docs/reports/2026-11-12_stored_sign_loop_vs_sr.md
sg = [(-0.495522, 23e-6), (-0.498158, 17e-6), (-0.498658, 9e-6), (-0.498709, 10e-6)]
sr = -0.497651
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ps.series(ax, range(4), [r8(e) for e, _ in sg], [s / K for _, s in sg], 0)
ax.axhline(r8(sr), color=ps.COLORS[1], ls="--", lw=0.8)
ax.axhline(r8(P0_M1), color=ps.GRAY, ls=":", lw=0.7)
ax.text(2.0, r8(sr) * 1.12, "SR, same network, same compute", fontsize=7, color=ps.COLORS[1])
ax.text(0.15, r8(P0_M1) * 0.78, "trained network's own sign", fontsize=7, color="0.35")
ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2e-2)
ax.set_xticks(range(4)); ax.set_xticklabels(["Marshall", "1", "2", "3"])
ax.set_xlabel("sign round"); ax.set_ylabel(r"$(E-E_K)/|E_K|$")
ps.save(fig, f"{out}/t8_badsign.pdf")

# good sign, good amplitude: trained network, stored amplitude rounds; runs/j1j2/r8x8_exp1_r2/ANALYSIS_R2_5pairs.md
gg = [(-0.4987428, 5.6e-6), (-0.4988565, 7.7e-6), (-0.4741716, 5.1e-3)]
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ps.series(ax, [0, 1], [r8(e) for e, _ in gg[:2]], [s / K for _, s in gg[:2]], 0)
ax.plot([1, 2], [r8(gg[1][0]), r8(gg[2][0])], ":", color=ps.COLORS[0], lw=0.8)
ps.series(ax, [2], [r8(gg[2][0])], None, 0, line=False, open_=True)
ax.set_yscale("log"); ax.set_ylim(5e-5, 0.2)
ax.set_xticks(range(3)); ax.set_xticklabels(["trained", "1", "2"]); ax.set_xlim(-0.3, 2.3)
ax.set_xlabel("stored round"); ax.set_ylabel(r"$(E-E_K)/|E_K|$")
ps.save(fig, f"{out}/t8_trained.pdf")

# good sign, poor amplitude: cheap network; runs/j1j2/r8x8_poor/grade/P0F/report.txt (8 chains each, quotable):
# start P0 -0.498418(11), exact signed round 1 P0U -0.498796(7), stored copy P0D -0.498760(9), kept 0.905(29)
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ch = [(-0.498418, 11e-6), (-0.498796, 7e-6), (-0.498760, 9e-6)]
ps.series(ax, [0, 1, 2], [r8(e) for e, _ in ch], [s / K for _, s in ch], 0)
ax.axhline(r8(P0_M1), color=ps.GRAY, ls=":", lw=0.7)
ax.text(1.0, r8(P0_M1) * 1.06, "trained network", fontsize=7, color="0.35", va="bottom")
ax.set_ylim(0, 1.2e-3); ax.set_yticks([0, 4e-4, 8e-4, 1.2e-3]); ax.set_yticklabels(["0", "4", "8", "12"])
ax.set_ylabel(r"$(E-E_K)/|E_K|\;(10^{-4})$")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["cheap start", "exact round 1", "stored round 1"]); ax.set_xlim(-0.3, 2.3)
ps.save(fig, f"{out}/t8_cheap.pdf")

# whole-state loop from a 31-parameter pair product (bad sign and amplitude), each round stored in one symmetric pair product;
# runs/j1j2/wsloop_8x8/r{1,2,3}/grade/grade/ST_*/E_mix.npy (quotable 8, 8, 5 chains); start 3.20(5)e-3 from r1/grade/ANALYSIS_BRIEF.md
ws = [3.20e-3, r8(-0.498663), r8(-0.498804), r8(-0.498844)]
wse = [5e-5, 11e-6 / K, 6.8e-6 / K, 9.9e-6 / K]
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ps.series(ax, range(4), ws, wse, 0)
ax.axhline(r8(P0_M1), color=ps.GRAY, ls=":", lw=0.7)
ax.text(1.6, r8(P0_M1) * 1.12, "trained network", fontsize=7, color="0.35")
ax.set_yscale("log"); ax.set_ylim(1e-4, 6e-3)
ax.set_xticks(range(4)); ax.set_xticklabels(["start", "1", "2", "3"])
ax.set_xlabel("stored round"); ax.set_ylabel(r"$(E-E_K)/|E_K|$")
ps.save(fig, f"{out}/t8_wsloop.pdf")
print("done")
