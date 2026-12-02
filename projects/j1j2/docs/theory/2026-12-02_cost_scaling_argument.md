# Does the loop's cost grow more slowly than training's? Paper argument (FN-lead, 2026-12-02)

PI 2026-12-02: "beats training at equal cost will probably be at most true for larger sizes ... we need a claim based on
some argument ... training is expensive to get both sign and amp right at higher sizes but our loop is not scaling the same".
Status: NOT DONE (argument written; legs L1, L3 open; no reviewer yet). It does not carry the project; it is the claim to keep in mind.

## Cost of each side, same units (E_L evaluations times the cost of one amplitude ratio, c(N))
Training to relative error eps:  C_tr = n_steps(N, eps) x M x z N c(N) x (1 + SR overhead).
Loop to the same eps:            C_lp = R(N, eps) x [ T(N) x z N c(N) + fit(T) ] + one final grade.
(z N c(N) = one local energy: every side pays it per configuration.)  [exact, bookkeeping]

1. [exact] Per configuration the two sides cost the same: one local energy. The loop has no per-sample advantage.
   Any advantage is in the counts: R x T against n_steps x M, and in the fit being a regression on given targets
   (no SR matrix, no energy-gradient noise).
2. [records] Counts at hand. Loop, 8x8: T = 1.32e6 rows per round, ~2.2 H100-h per round (STORAGE l.3249).
   Training, 10x10 ViT: M = 6000, ~1.4e4 steps = 8.4e7 samples, ~1900 A100-h (Rende 2310.05715; literature file l.70, l.137).
   One loop round therefore uses ~60x fewer local energies than that training. Not the same size or network: indicative only.

## The three legs of "the loop grows more slowly with N"
L1. Rounds R do not grow with N. [exact tests only] Exact map: iterations flat from 16 to 36 sites (TRIED_IDEAS C1).
    With a copy the loop stops where round gain = copy loss; R to reach that floor is not measured at any size > 36.
L2. Pool size T(N) for a round grows at most ~N. [conj, 50%] No derivation, no measurement beyond 8x8.
L3. The copy keeps a fixed share of a round as N grows. [open, the weak leg] 6x6: copy loss 5.7-6.4e-6 per round, floor
    ~9e-6 (O2b, C9). 8x8: network copy 1.03(25) of a round (not quotable), pair-product copy 0.28-0.30 (S159). Nothing at 10x10.

## What the literature says about training's side (this cuts against the size argument)
Published scaling law, square J1-J2 at 0.5, L = 12-20 (literature file l.144): V-score ~ A f^-0.86 N^0.93, f = total
forward FLOPs. At fixed V-score, f ~ N^1.08: training cost per unit accuracy grows about LINEARLY with N. So the
published evidence does not show training exploding with size. It shows two other things:
 (a) diminishing returns: halving the error costs 2.2x the compute at any size;
 (b) the power law SATURATES beyond ~12 layers: past that, more compute stops paying.
Our own curve shows (a)/(b) at 8x8: rb8_prod gains 1e-4 per H100-h at steps 200-1000 and 2.4e-5 per H100-h after
(docs/audits/2026-12-02_goal_parts_existing_data.md 'Equal cost').

## The claim that survives [conj, 45%]
Not "the loop scales better with N" (no evidence either way; L3 open; the published law is mild in N).
But: "where training has flattened, a loop round still gains", because the round's gain comes from an exact
projection step (P0 -> K = 1.88(15)e-4 at 8x8) and not from an energy gradient. Break-even (derived, unvalidated):
a stored round must keep > C_round x (training rate) = 2.2 H100-h x 2.4e-5 = ~5e-5, i.e. ~30% of the exact round.
This is testable at ONE size, now, from a late training snapshot; it does not need 10x10. Size enters only through
(b): if training saturates earlier in relative terms at larger N, the loop's window opens wider there.

## What would decide it on paper / from data
- L3 at fixed N: the copy's kept share q per round against the round gain, measured for rounds 1-3 (G1-G3 record it).
- Training flattening vs N: read from published curves (energy vs steps at 10x10, 16x16), not yet done.
- Why a published stored Lanczos loop stopped high at 10x10 (Wang-He-Lu 2502.01264, -0.496102(7)): worker reading,
  results/literature/2026-12-02_wang_he_lu_2502.01264.md. PI's point: their loop does not correct signs each round.

## Wang-He-Lu 2502.01264, read in full by a worker (results/literature/2026-12-02_wang_he_lu_2502.01264.md)
CORRECTION (FN-lead): I called it "a similar stored loop that ended high at 10x10". Wrong. They never iterated
(Sec. III.C: "Due to limited GPU computational resources, we have not done it yet"). It is ONE Lanczos pass from a
Marshall-sign start: 10x10 J2=0.5 -0.495627(6) -> -0.496102(7), new sign and amplitude networks per Lanczos state, no
fixed node. Their stated limit (Sec. IV): "the accuracy of the supervised learning limits the efficiency of convergence";
sign accuracy 100% / 95% / 89% at L = 4 / 6 / 10 (Table I). So it is not evidence against an iterated loop. It IS
evidence for leg L3 being the weak one: their copy degrades with size. Our one pass at 10x10 (T-BAD10) reached
-0.496019(79), about the same place; our three stored rounds exist only at 8x8 (A50).
