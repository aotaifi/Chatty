# PLAN_tensor: fermionic tensor network as the storing form (angle of j1j2)

Opened 2026-12-20 by the FN-lead at the PI's request (PLAN.md, 'PI messages', 12-20 22:0x: "have a worker be a lead on it ...
do a literature understanding deliver you ... his concise plan and test"). Angle lead: this session. Reports to: FN-lead.

## The question (one)
In our loop a round applies one Lanczos-type step, (1 + beta (H - E)), to a Gutzwiller-projected singlet pair product
(J1-J2 Heisenberg, J2/J1 = 0.5, periodic square lattice, 6x6 and 8x8) and must then STORE the result in a form whose cost does
not grow. A single pair product cannot hold the step: at a trained state the step is, to first order, exactly what the form
cannot change (ROADMAP 'STATE ON ONE PAGE' 5c; theory items 88a, 91). Tensor networks are the one class where a local step stays
inside the family (the links grow) and storing is a truncation with a known error.

**Can a state like ours, written as a fermionic tensor network whose free limit is the pair product, take one Lanczos step and
be cut back with a known error; at what cost per amplitude <x|psi>; and what is the smallest exact test that could prove the
idea wrong?**

Second, smaller: the PI's hybrid, a determinant whose entries depend on the configuration through tensors ("tensor backflow",
arXiv:2308.11823). What exactly is the form; is the FN-lead's reading right that it is a tensor-parametrised member of class A
(theory item 92b) and so loses the controlled storing (addendum to item 103)?

## What the answer must face (our constraints, not the papers')
- We need AMPLITUDES at given spin configurations, and ratios to ~130 exchanged neighbours per configuration at 8x8, because the
  state is used as a guide for fixed-node Monte Carlo. A form that gives only expectation values does not serve.
- Periodic boundaries, 36 and 64 sites; total-spin singlet; the sign structure of a projected pair state.
- Accuracy scale: the small network sits 0.67e-4 (relative) above the best network's reference at 8x8; the target is 1e-5.
  A form that cannot represent our starting pair product to better than ~1e-4 relative in energy at affordable link size is dead.
- The loss on storing must be stated as a number that falls when the link size grows.

## Read first (in this order)
1. `/project/theorie/a/A.Otaifi/CLAUDE.md` (you are an angle lead), then `CLAUDE.md` here (points 1, 2, 6, 9, 10: derive before
   test; a cause is a mechanism; plain words).
2. `docs/roadmap/ROADMAP.md`, 'STATE ON ONE PAGE'.
3. `docs/theory/2026-11-26_resting_energy.md`: items 88a (l. 3393), 91 (l. 3488), 92-94 (l. 3526), 101 (l. 3842), 103 and its
   addendum (l. 3924, 3948). The addendum lists the papers; only their abstracts were read.
4. `grep -i 'tensor\|PEPS\|MPS' TRIED_IDEAS.md FOUNDATIONS.md` before proposing anything.
5. Skills: `second-brain` (search it, then ingest what you read), `tensor-networks`, `paper-check`, `theorist`.

## Papers to read IN FULL (then follow their references where the question needs it)
arXiv:2208.04566 (projected d-wave pair state as Gaussian fPEPS + Gutzwiller), 2208.04623, 2306.10457 (projected Gaussian fPEPS
as variational states), 2308.11823 (tensor backflow), 2611.26604 (neural Gaussian PEPS, exact contraction O(N^3/2)).
Likely needed from the references: the original Gaussian fPEPS construction; imaginary-time evolution of fermionic PEPS with
truncation (simple / full update) and its known accuracy on frustrated spin models; sampling amplitudes of a PEPS
(single-layer contraction); any tensor-network result for THIS model at J2/J1 = 0.5 with energies we can compare.

## Deliverables (to the FN-lead; done = all three exist and item 3 can fail)
1. `angles/tensor_network/LITERATURE.md`, at most two pages. Per paper: the form in one equation, the assumption it rests on,
   whether our problem breaks it, and the number that matters to us (link size needed, cost per amplitude, best energies on a
   comparable model). Mark every statement: read in full / abstract only / my inference.
2. `angles/tensor_network/PLAN_AND_TEST.md`, at most one page: the route in checkable pieces with a time each, OR the term that
   kills the idea on paper. Say which of these it is in the first line.
3. In the same file, ONE test that can fail, on the smallest exact case that is not trivial (exact tables exist at 4x4 and 6x6;
   ask the FN-lead for paths): the quantity, the prediction written before any number, the kill line, the null reference and a
   deliberately broken version, all in the same output. DESIGN ONLY.

## Limits
- Theorist mode. No Slurm job, no GPU, no training, no build of a production code. Allowed: reading, deriving, and toy numerics
  that check an identity (a few lines, minutes, workstation CPU, written under `angles/tensor_network/`).
- Write only: this file, `angles/tensor_network/`, the second-brain wiki (ingestion), and dated lines appended to
  `delta_today.md` prefixed `tensor-lead:` with the time taken from `date`. Do not edit `PLAN.md`, the ROADMAP, the theory
  account or anything under `ansatz/`. Commit only your own files; never stash, reset or switch branches.
- Questions go to the FN-lead, not the PI and not the amp lead. Astra is available for a blind check of a derivation
  (root CLAUDE.md §1); name the job folder `<date>_j1j2_tensor_<topic>`.
- Report when the three deliverables exist, or earlier if the idea dies on paper. The report is five lines: verdict, the one
  mechanism behind it, the cost per amplitude, the test, what you are least sure of.

## State
- 2026-12-20: opened; nothing read in full yet.
- 2026-12-20 (late): five papers read in full (2306.10457 without its SM). Deliverables written: angles/tensor_network/LITERATURE.md,
  PLAN_AND_TEST.md, notebook_storing_2026-12-20.md (S1-S6), toy_fixed_bond_storing.py/.out. VERDICT: KILL as a storing route
  [exact: d log F/d theta = beta dE/d theta, so fixed-bond truncation stalls at the family optimum like the pair product, 5c];
  what remains is growth in bond dimension, which needs non-Gaussian tensors and approximate torus contraction (~D^6). Decided by
  test T (designed, not run): Nambu Schmidt count of the stored f; kill if m(1e-3) > 32 at 8x8 (predicted, 60%).
  Tensor backflow (2308.11823) = class A with distance-1 single-spin features: FN-lead's reading confirmed.
  Waiting on: FN-lead (paths of the 6x6 and 8x8 stored pairings) and the PI's "now test it" for T. Second-brain ingestion done.
