# PLAN_results (angle: what can the j1j2 project report?) - angle lead, started 2026-12-01 by FN-lead for the PI

## Question (PI, via FN-lead, 2026-12-01)
Spec: "Decide, for the PI, what the j1j2 project has shown so far that can be reported as a result, and what has been circular effort."
Optimistic in what is looked for, strict in what is accepted. Reading and judging only: no runs, no jobs, no deletions, no paper edits.

## Done-test (can fail)
- Every number in the report was re-read by me from its source file and carries that path. A number I could not re-read is marked "not verified".
- Every "new" claim has a literature search behind it, with arXiv ids and "abstract only" where that applies.
- At most ten candidate rows, ranked; a second table of repeated mechanisms with test counts; a three-line verdict.

## Budget
One day (2026-12-01). No compute.

## What I read
- CLAUDE.md (project agreement), FOUNDATIONS.md, docs/audits/2026-11-30_tried_ideas_gaps.md: in full.
- PLAN.md: 'THE LOOP AS IT STANDS', 'PI TASK 2026-11-30', 'THE DESIGN', 'Where we stand', 'What we understand', 'Dead ends', all step backs, 'State for a fresh FN-lead', Cockpit. Not read line by line: l.199-480 (October test log), Queue, Running.
- docs/theory/2026-11-26_resting_energy.md: l.587-685 (all sections dated 2026-11-30) in full; earlier sections by heading only.
- STORAGE_PROBLEM.md: by heading; read 'BOTH FACTORS ON THE BASE (Eb)' and its two RESULT blocks, 'SIGNED-COPY BOUND', 'RELAXED COST', '8x8 STAGE 1, K AND P0'.
- TRIED_IDEAS.md: header, rows S150-S158 by me; the whole file by a helper (read-only) for the mechanism counts; its counts are labelled as such in the report.
- docs/reports/: all seven, first block of each. handoffs/2026-11-30-loop-design-and-copy-cost.md. results/literature/J1J2_BENCHMARKS_COST.md l.1-60.
- Memory: the j1j2 entries of MEMORY.md and the four files they point to that bear on this question.
- Source files re-opened for numbers: listed per row in docs/reports/2026-12-01_what_we_can_report.md.

## Not done
- PLAN_sign.md, PLAN_pfaffian.md, delta_today.md were not read (only grepped for paths).
- No derivation was re-derived by me; the two toy-check scripts were not re-run (their existence was checked).

## Deliverables
- docs/reports/2026-12-01_what_we_can_report.md
- handoffs/2026-12-01-what-we-can-report.md

## Talk structure (agreed with the PI 2026-12-08)

Master grid: start sign (good/bad) x start amplitude (good/bad), 8x8, relative error to K = -0.4989409(41).
- bad sign, good amp: DONE, Marshall on |M1|, 3 stored sign rounds, 15-fold, beats SR at equal compute (docs/reports/2026-11-12_stored_sign_loop_vs_sr.md).
- good sign, good amp: DONE, one stored round 1.14(10)e-4/site below P0, round 2 breaks (S168, runs/j1j2/r8x8_exp1_r2).
- good sign, bad amp: RUNNING, cheap network (signs right after ~100 training steps, FN-lead 12-08). Start 1.05(2)e-3; exact round 1 amp only 6.7(3)e-4; with sign changes 3.5(3)e-4 (2/8 chains, interim). Stored rounds: none graded.
- bad sign, bad amp: approved 12-08 (cheap amplitude + Marshall), not started.

Talk order: idea (identity + design) | 6x6 exact proof of principle | storage needs two PPs | 8x8 grid | limits | claim.

Deck (2026-12-08, artifact GzUnLPRb3tEiAR7vd8E2JW v17): slides 7-17 rebuilt in relative error; figures from docs/deck_slides/plots_talk.py; old r8x8, r8x8s, networks, optimisers moved to backup (r8x8 aside carries the S123 correction); bottlenecks replaced by limits.
PI's audience questions -> where answered:
1. How does it work: idea + design slides.
2. How much better than a classic NQS: bad sign: beats SR at equal compute. From a trained network: fair equal-cost SR test approved, not started (GAP).
3. Our network vs a classic NQS: same classes, but fitted to the corrected state each round, not trained on the energy.
4. How hard are sign/nodes: SR stays trapped near Marshall (moved 1.6% of configs); supervised sign storage works; amplitude near nodes is what is hard to store.
5. Scaling: 6x6 and 8x8 only; 10x10 nothing finished (GAP).
6. Out of a wrong state: (a) exact loop, 4x4 and 20 sites, nothing stored (A18, results/bad_start/README.md, fig_excited_start.png): from an excited state or random signs it reaches the ground state whenever the start holds any ground-state weight in the same symmetry sector (down to 1e-8); a pure eigenstate is a fixed point; another symmetry sector stays trapped. (b) 8x8 stored: bad sign yes; bad amplitude running; both bad not started.
7. Problems: storage fails beyond round 1 near a good network; a stored round costs about what the exact step costs; heavy local-energy tails.
8. Worth it for a trained NQS (no further training): FN alone: 10x10 ViT 1.0(1.2)e-5 rel, 8x8 trained M1 1.65(25)e-4 rel (not ~0); one Lanczos step + FN ~4e-4 rel at 8x8; FN alone on the cheap start ~5e-4 rel. One table with paths owed (PLAN.md l.21).

## Cockpit
- STATUS (done, medium): Audit of what the j1j2 project can report is written; see the report dated 2026-12-01.
