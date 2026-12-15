# Derivation and numerical decision rules, before the calculations

2026-12-15. All energies below are total energies unless divided by N.

## A. Residual-driven enlargement

Write the unprojected singly occupied singlet pair state as
`D_f(x)=eta(x) det M_f(x)`, `M_ab=f_(u_a,d_b)`, and the projected state as
`psi=P_G D_f`. The diagonal f_ii never enters; every off-diagonal symmetric
entry is free. Projection does not require f itself to respect space symmetry.
The normalized tangent is J, and `r_perp=(1-J J^+)(H-E)psi`.

**Exact.** A pair derivative has ratio `tr(G delta M)` away from zeros,
where G=M^-1; its amplitude is a cofactor polynomial at zeros. A spin exchange
replaces one row and one column. Without sorting their labels, write
`M'=M+u v^T+s t^T`. Its determinant ratio is
`1+v^T G u+t^T G s+(v^T G u)(t^T G s)-(v^T G s)(t^T G u)`.
The physical ordering parity must also be included. Thus the local energy
has occupation-dependent constant, linear-G and quadratic-G terms. Projection
requires signed component weights `D_f(gx)/sum_h D_f(hx)`, not one inverse
matrix for the projected state. Subtraction of the old tangent does not in
general leave just the quadratic term.

**Exact constructive PP closure.** For spin half,
`S_i.S_j=T_ij/2-1/4`, with T the physical spin swap. In the canonical fermion
ordering used by the determinant, `T_ij D_f=-D_(Q_ij f Q_ij^T)`.
The minus sign is the parity of the site transposition. Since H commutes
with the symmetry projector,
`H psi=-(sum_b J_b)/4 psi - (1/2) sum_b J_b P_G D_(Q_b f Q_b^T)`.
This gives all new seeds directly from H and f. Each pair-matrix change has
rank at most two. The span of these bond-transposed PP seeds plus the old
tangent contains r_perp exactly. A single tied linear combination H psi is
the smallest nonzero Hilbert-space enlargement (one scalar gate); it is an
operator application, not generally one additional PP. The minimal number
of free nonlinear PP components is not given by a rank count of G.

**Exact selection statistic on full support.** Let q=r_perp/psi and Z be
new log-derivative columns, orthogonalized against 1 and the old scores in
the psi^2 metric. Define `b=<Z q>`, `K=<Z Z^T>`. The captured squared norm is
`b^T K^+ b`; its fraction of the unresolved variance is this divided by
`<q^2>`. For a single new coordinate it is `b_k^2/K_kk`. A rank-controlled
solve on training samples and evaluation on independent samples is required.
This ranks infinitesimal decreases at fixed physical norm, not fully refitted
finite energies or FN gains.

For new PPs use the bond-transposed seeds, then variationally optimize the
seed itself by maximizing residual overlap. For local backflow expand
`delta f_ij(x)=sum_mu B_(ij,mu) e_mu(x)` in a systematically complete local
spin-environment basis and contract its derivatives with G before symmetry
projection. For correlators expand the residual in spin monomials, ordered
by support radius and degree. Their conditional residual correlations give
the new coefficients; neither a finite radius nor a low degree is exact
without an explicit approximation assumption. Projection can break total
spin conservation for generic spin-environment backflow/correlators.

Exact Hilbert-space closure, zero movement and fragment separability are
different requirements. Additive directions can change nodes; a bounded
postprojection exponential factor cannot. A finite linear Krylov/PP sum is
not generically size consistent. Local exponential correlators and fragment
local backflow factorize for disconnected fragments if the underlying state
and symmetry projection do; global projections and a fixed global PP budget
need a separate separability check.

## Numerical gates

Use the sibling's validated 4x4 Hamiltonian and full group/spin-flip orbits.
Optimize all 120 off-diagonal real symmetric pair entries, not only the five
distance shells. Check normalized analytic derivatives by finite differences,
singlet character, variational gradients, residuals, different starts, and the
identity above including its deliberately wrong plus-sign version.

**Potential obstruction to A3, written in advance:** 4x4 has a small symmetric
singlet sector. The projected 120-parameter PP might already contain its
ground state. If energy, overlap and residual certify this, growth shares
are 0/0 rather than useful percentages, and cosine/relative error of a zero
FN gradient are undefined. Do not manufacture a restricted PP minimum to
avoid this. Report this outcome and, if useful, label any perturbed-state
walker test as a control rather than the requested nonzero-gradient case.

For a nonzero residual, report the incremental projected shares, actually
refit all old and newly active parameters, independently rebuild H_FN for
each endpoint, and repeat at least three stages. A direction with known
small-step score must agree with the exact finite difference at decreasing
step sizes. A mismatch in finite reoptimized rank is not a failure of this
first-order theorem.

## B. Fixed-node gradient and walkers

Stay inside a nonzero-guide sign chamber, with a simple FN eigenstate phi.
For `O_k=partial_k log|psi|`, differentiating the sign-flip potential gives
the diagonal observable
`A_k(x)=sum_(bad y) H_xy psi_y/psi_x [O_k(y)-O_k(x)]`.
**Exact:** `partial_k E_FN=<A_k>_(phi^2)=sum_x O_k(x) gamma_x`.
Mixed walkers have density `m=|psi phi|/Z`, not phi^2.

In the positive sign frame a=|psi|, define
`h_T(x)=[exp(-T(H_FN-E_FN)) a]_x/a_x`.
**Exact finite projection identity:** descendant-weighting an equilibrium
mixed ancestor gives `<A h_T>_m/<h_T>_m`. Its limit is the pure expectation;
its finite-T bias is generically O(exp(-Delta T)) with spectral-overlap
coefficients, assuming a gap Delta>0. A two-sided path midpoint uses
`[exp(-T(H_FN-E_FN)) a]_x^2` and has the same exponential convergence in each
end's distance from the midpoint. Finite population and correlated ancestry
are additional errors, not removed merely by longer forward walking.

For independent weighted ancestor contributions, asymptotic ratio variance
is `Var_m[D_T(A-g_T)]/(n <D_T>_m^2)`; replace n by effective independent
samples for a correlated population. Future weights approach phi/a on
average but their stochastic second moment can grow with projection length.
Its growth is controlled by a tilted generator (roughly an exponential of
the integrated branching-energy covariance), not universally by the gap.
Small gap demands longer projection; poor guide overlap and small guide
amplitudes make reweighting and population coalescence worse.

**Exact mixed-plus-correction identity:** if `R=phi/a`,
`g=<A>_m+Cov_m(A,R)/<R>_m`. The common extrapolation
`2<A>_m-<A>_(a^2)` removes the first-order wavefunction error only when all
needed ratios and moments are regular; it is not an unbiased replacement.
Correlated finite differences give O(h^2) central-difference bias in a fixed
sign chamber; variance is `[Var(E+)+Var(E-)-2Cov(E+,E-)]/(4h^2)`.
Good shared paths can cancel this divergence locally, but changing FN rates
requires path likelihood reweighting or a coupled sampler, not just changing
endpoint weights. Reweighting ESS can collapse with N and projection time.

Guide zeros are a genuine obstruction: ratios in H_FN, score derivatives,
and the mixed-to-pure factor may diverge. At an exact node the derivative
and support conditions must be defined separately. No universal finite
variance, gap-only cost law or fixed 8x8 overhead follows from the formula.

For stochastic checks preserve the actual branching transition, record
walker-generations, forward length and population, compare against the
full-space FN gradient, and include the deliberately biased mixed estimator.
Use multiple independent seeds and expose finite-length bias separately
from stochastic fluctuation. No claimed 8x8 cost multiplier without a measured
observable variance, correlation time and descendant effective sample size.
