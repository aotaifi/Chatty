# Two questions after ../astra_saturation_20261215/ANSWER.md (blind consult, 2026-12-15)

Same model and conventions as the sibling folder (spin-1/2 J1-J2 square lattice, J2/J1 = 0.5, lattice fixed node). Reuse its code.
The 8x8 state of interest: ONE singlet pair product (pairing determinant / Pfaffian with a general symmetric pair function, 2016
parameters) projected on the full space group and spin flip. Three stored rounds of the c = 0 loop have run; the stored share of the
step fell 0.99, 0.85, ~0.25.

## A. A constructive rule for growth
The correction the form cannot absorb is r_perp = (1 - P)(H - E) psi, P the projector on the form's tangent space. We want a RULE
that reads the degrees of freedom to add off r_perp, rather than scoring a hand-made menu.
A1. On paper, for a (projected) pair product: what is the algebraic structure of r_perp in terms of the inverse pairing matrix
    G(x) and the pair function f? What is the smallest enlargement of the form whose tangent space contains r_perp exactly, and what
    are the cheaper enlargements that contain it approximately? For each, say which part of r_perp it can and cannot hold, whether it
    can move zeros, and whether it is size consistent.
A2. Propose a concrete, computable statistic of r_perp (estimable from samples of |psi|^2 with local energies and G) that tells
    which new parameters to add first, for at least: (i) more pair-product terms, (ii) configuration-dependent pair function
    (backflow) with a local environment, (iii) correlator / Jastrow factors. State what is exact and what is assumed.
A3. Check on 4x4 with a real pair product: a general symmetric pair function with ALL its symmetry-allowed parameters optimised to
    its variational minimum (not a one-parameter family), projected as above. At that minimum compute r_perp, the share of
    |r_perp|^2 held by each enlargement of A2 at first order, and the re-optimised E_var and E_FN gains. Does the statistic of A2 pick
    the right first parameters? Repeat growth for several stages: do the gains persist, and how does the held share evolve?
A4. If feasible on 4x6 or 6x4 (exact, with symmetry), one data point on how the shares change with size.

## B. Estimating the fixed-node slope with walkers
gamma_x = psi_x sum_y C_xy phi_y^2/psi_y - phi_x^2 sum_y C_xy psi_y/psi_x (C = H on sign-violating bonds, phi = fixed-node ground
state, psi = guide); grad_theta E_FN = sum_x O_k(x) gamma_x.
B1. Derive estimators of grad_theta E_FN from a standard importance-sampled fixed-node GFMC run (walkers distributed as psi phi,
    with weights), e.g. forward walking / future-weight estimators, reptation-type path estimators, correlated-sampling finite
    differences of E_FN, or a Hellmann-Feynman form with the mixed distribution plus a correction. For each: bias, the variance and
    how it scales with the forward-walking length, the gap, the system size and the distance psi-phi; and what is singular near
    guide zeros.
B2. Test on 4x4 with an actual stochastic walker simulation (a simple continuous-time or discrete GFMC of H_FN with importance
    sampling is enough) against the exact gradient from the full-space solution, for the pair product of A3 at its variational
    minimum: cosine with the exact gradient and relative error versus number of walker-generations and forward length. Include a
    deliberately broken estimator (mixed distribution in place of the pure one) and show the test detects it.
B3. Say which estimator you would use at 8x8 and what it would cost relative to one fixed-node energy measurement of equal
    statistical quality; say what could make it fail there.

## Deliver
ANSWER.md in this folder: paper arguments labelled exact / conditional / conjecture, tables, scripts, and what does not transfer to
8x8. CPU only, no cluster jobs, no deletions, write only in this folder (scratch under
/scratch/a/A.Otaifi/astra/2026-12-15_j1j2_growth_rule/). If time runs short, do A1-A3 and B1 fully before B2, A4, B3.
