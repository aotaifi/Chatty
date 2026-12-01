# Handoff 2026-12-01: what j1j2 can report, and where it circled

For a reader who was not in the session. Full table: `docs/reports/2026-12-01_what_we_can_report.md`. Plan: `PLAN_results.md`.

## What was built
A reading-only audit for the PI: ten candidate results ranked, each number re-read from its run file; a table of repeated mechanisms with test counts; a three-line verdict. No runs.

## Verdict
- No paper-sized result on the goal. One stored round + Lanczos at 8x8 is 0.85(61)e-5 below the baseline, 1.4 sigma.
- Reportable today: (1) from a poor sign at 8x8, the stored sign loop beats SR by 1.06e-3 (59 sigma), but stops above the trained network's own sign; (2) fixed node adds 5(6)e-6 to a strong 10x10 network; (3) the 8x8 baseline itself, reproduced twice; (4) closed shortcuts with numbers.
- About a third of ~376 tests repeated ten closed mechanisms with nothing kept.

## Why (the understanding)
- The correction a round makes is a function of the base's neighbour values. Most failed lines tried to obtain it without paying for those values.
- The identity "fixed-node factor = Lanczos factor with a local step" is exact but is one Jacobi step, known elsewhere. At 6x6 it gains 1% at truly equal cost; the larger gains quoted include a second Lanczos step.
- The neighbour-sum sign rule is the local field of a published Ising model of the sign (arXiv:2207.10675); the loop is proposed in arXiv:2609.16308.

## Rejected, and why
- "First lap keeps ~70% of a round at baseline cost": the ratio mixes two definitions and needs a second step. Kept the raw numbers only.
- The four-case bound as a result: exact, but 22x loose and a corollary of ten Haaf Eq. 14. A lemma.
- Calling the 6x6 loop wins a result: exact tables, a near-exact guide, and they did not transfer to 8x8.

## Three things to understand
1. "Baseline" = network x one Lanczos factor, then fixed node: -0.498946(5) at 8x8.
2. A 6x6 number "graded" in the records includes one more Lanczos step than the guide has.
3. The literature check was done by a helper through a page reader; the arXiv keyword search was rate-limited. Before any novelty claim goes in a paper, read Sorella cond-mat/0310781 and rerun the search.

## Not done
PLAN_sign.md, PLAN_pfaffian.md not read. Rows marked "not re-read" in the report. Mechanism counts are a helper's classification of the index.
