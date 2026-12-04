# One stored round at 10x10 against training at equal compute (amp lead, 2026-12-04; design only, nothing submitted)
PI approval via FN-lead (12-04): "yes". Ceiling 45 H100-h in total, grades included. One round, no round 2.

## Claim tested
One stored S1-class round on our own 10x10 network beats the same network trained on by SR for the round's algorithm cost.
- Records behind it (audit 'One round vs training at the same point'):
  - 10x10 late training gains ~7e-6 per H100-h;
  - at 8x8 a stored round 1 kept 1.14(10)e-4 for ~2.2 H100-h.

## Start and round
- B_0 = rbL10_prod params_04150 (VMC -0.497267/site, 13,232 params, translations, 4096 chains in state.npz). Sign frozen at its own.
- psi_1 = B_0 exp(net_1(spins, B_0 one-hop ratios)): the lin_s1 recipe (55k steps).
  - Target r_1 = ln|1 + alpha (E_L[B_0] - E)|, with alpha and E from B_0's p=1 moments (vmc_moments.py, as consts.json for M1).
  - "Anchored as at 8x8": the round-1 net is trained from zero output (its init), the same recipe as the S1 fit that worked. There is no from-scratch refit of an earlier head: S168's failure mode belongs to round 2 and does not arise here.

## Arms (all bare FN, same code, two-swap f64, paired chains: same seeds and X0 per pair)
| arm | guide | what it costs |
|---|---|---|
| a | P0 = sgn(B_0)\|B_0\| | grade only |
| b | psi_1 | algorithm C_alg = pool + targets + fit, then grade |
| c | B_0 trained on by SR for C_alg H100-h (~2.5 h = ~600 steps at the logged 15 s/step, resumed from state.npz with lr_end) | C_alg + grade |
| d | B_0 x e^{net}, net = 0, trained by SR for C_alg | only if the budget allows after the pilot |

## Registered prediction (before any target is built)
- Term: the gain of one Lanczos step per site scales, to first order, with the energy variance per site of the guide.
- train.json, mean of the last 200 steps: var 0.002239 at 10x10 against 0.001481 for M1. Ratio 1.51.
- Stored gain at 10x10: G_b = 1.14e-4 x 1.51 x (q_10/q_8) ~ 1.7e-4 if the copy keeps what it kept at 8x8 (q 1.03(25)) [conj, 50%]. Band 0.8-2.5e-4.
- Arm c over the same ~2.5 H100-h gains ~2e-5 (late rate 7e-6/H100-h, noisy) [derived].
- Predicted (b) - (c) ~ -1.5e-4.
- PASS: (b) below (c) by > 3 sigma_diff.
- KILL: (b) - (a) resolved above -1e-5 (gain < 1e-5), or (b) >= (c).
- Terms to read on a miss:
  - (i) q_10 = held-out fit ratio and pool-estimated kept share (8x8: 0.125 and 1.03);
  - (ii) the pool estimate of the exact round gain against the 1.51 variance scaling;
  - (iii) off-pool behaviour of net_1.

## New code at 10x10 and its known cases (before any production run)
1. **The 8x8 grader made L-generic:** grade_hl.py, gfmc_b2.py and pp2_lemma.py are 8x8-specific (G8_PROD8, gfmc_aug8 asserts sys == 8). Also, pp2_lemma's dedup key is one uint64 and collides above N = 64 (10x10 prep note).
   - Known cases:
     - L = 8 regression: bit-identical E_mix on a K-run chain prefix.
     - L = 10 E_L[B_0] from the grader against rbmpp_eval's direct local energy on 1000 configs, to 1e-10.
     - Multi-word key collision test (distinct configs never share a key; a broken 64-bit key must collide).
   - Two-swap against one-swap at L = 10: <= 1e-7.
2. **Target builder at theta = 0:** reproduces the grader's E_L[B_0] on pool rows to 1e-10. Broken version: the wrong-hop variant must differ.
3. **Off-pool check of net_1, BEFORE any psi_1 grade:**
   - Compute max|net_1| and its 99.99% quantile on the P0 pilot's walker configurations (saved X at block ends), and compare with the pool's range.
   - STOP if any walker config has |net_1| > 3x the pool's 99.99% quantile, or E_L[psi_1] on those configs has |E_L - E| > 50 sigma_EL.
   - Broken version: a net with one weight scaled x100 must trip it.

## Pilot (step 1, before sizing; inside the 45)
- P0 bare FN, 4 chains x 80 blocks on H100. Measure: s/block, per-block sd, tau, and the Hill tail index on block maxima (tail_exponent.py; 8x8 a ~ 2). Save walker configs for check 3.
- Provisional scaling from 8x8: s/block x5 (the VMC step ratio 15.0/3.0 s), so 8x8 S1's 6.6 s gives ~33 s/block. Per-site sd ~2.3e-4 (8x8 2.85e-4 x (64/100)^0.5). Pilot cost ~3 H100-h at 33 s x 320 blocks.
- Sizing rule: blocks per arm = 2 tau (1.3 sd)^2 / sigma_arm^2 (1.3 = the tail-aware factor at a ~ 2).

## Budget (H100-h; provisional until the pilot)
| item | H100-h |
|---|---|
| pilot (P0, 4 x 80 blocks) | ~3 |
| constants of B_0 (vmc_moments, 2 x 40 sweeps) | ~1 |
| pool: VMC draws from state.npz chains, Born + one tempered rung (beta 1/2), ~450k rows | ~0.3 |
| targets E_L[B_0] on the pool (8x8 0.06 x 5) | ~0.5 |
| fit (lin_s1, 55k steps; 8x8 1.2 A40-h x ~3) | ~1.2 |
| arm c SR (= C_alg, ~2) | ~2 |
| arm d SR (optional) | ~2 |
| off-pool check | ~0.3 |
| grades: what is left | ~33 with d / ~35 without |

- **Affordable sigma, with the provisional sd and 33 s/block:**
  - 3 arms (a, b, c) at ~11.7 H100-h each = ~1280 blocks: sigma_arm ~8.3e-6, sigma_diff unpaired ~1.2e-5.
  - 4 arms: ~1.4e-5.
  - Pairing may cut either.
- **Against the prediction:** (b)-(c) ~ -1.5e-4 is ~10 sigma_diff, so 1.2-1.4e-5 suffices; 1e-5 is not needed.
- **If the pilot's sd or s/block come out >1.5x worse:** drop arm d first, then grade (a) at half precision. (a) only needs (b)-(a) resolved from 1e-5 on the KILL line, which is a ~10x larger effect.

## Placement and records
- Run dir /project/theorie/a/A.Otaifi/runs/j1j2/r10_round1 (< 500 files: pack per-block outputs; pool and targets as single arrays).
- Cards by finish time at each submission: Paderborn express showed GRES-minute pending on 12-03; normal QoS ~1.5 days; theorie A40/H100nvl.
- Every job gets a watcher and a VERDICT line. ANALYSIS_BRIEF.md carries these lines verbatim plus paper/data checks (this file; audit section; S159/S168; STORAGE 'K BASELINE 8x8').

## Order and dates (if go on 12-04)
- 12-04/05: code (1), known cases (1)-(2), constants and pool.
- 12-05: pilot. Targets, then fit, in parallel.
- 12-06: off-pool check (3); arms c/d SR; sizing from the pilot.
- 12-06..08: grades (b), (a), (c), (d).
- Result ~12-08/09, depending on queues.

## Not covered
- A second seed of the fit: out of budget.
- Rounds >= 2: excluded by FN-lead, and S168 says the S1 class rests after round 1.
- Whether the training arm's FN grade gains more than its VMC: arm c measures it directly.
