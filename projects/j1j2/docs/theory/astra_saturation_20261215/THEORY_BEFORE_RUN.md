# Derivation and numerical contract, before the new 4x4 calculation

2026-12-15. Real normalized states, J1=1. Energies in equations are total.
The requested numerical work follows this derivation. No 8x8 mechanism is
identified from three rounds alone.

## Q1: what a stored step measures

Let r=(H-E)psi, T be the physical normalized-state tangent space, and P its
orthogonal projector. The c=0 target is proportional to psi-tau*r; the shift
Lambda is absorbed into tau when its prefactor is nonzero. For small tau an
exact local overlap fit gives delta=-tau*P*r+O(tau^2). Thus

    D=tau^2 ||r||^2+O(tau^4),
    I_min=tau^2 ||(1-P)r||^2+O(tau^3),
    kept variational share = ||P*r||^2/||r||^2+O(tau).

These are local statements, not identities for finite steps. For a finite
stored state choose its phase and write it as (psi+v)/sqrt(1+v.v), v.psi=0.
The EXACT energy change is [2*r.v+v.(H-E)v]/(1+v.v). For the target put v=-tau*r.
This gives an exact, measured decomposition into gradient and curvature terms.

With a truncated fit delta=-eta*tau*P*r, the leading kept share is eta*f,
where f=||P*r||^2/||r||^2, but 1-I/D=eta*(2-eta)*f. Thus even in a linear
model I/D alone does not determine the energy share. More generally the
optimizer error e inside T contributes -r.e/(tau*||r||^2) to that share and
||e||^2 to the infidelity at this order. Gradient descent on the local quadratic
fit retains mode j by 1-(1-h*lambda_j)^m: compare fit effort with this spectrum.
Pool noise adds a random tangent force; support failure misses configurations
at which the old guide is zero. Full sums remove sampling, not optimization.

A restricted variational stationary point satisfies P*r=0 despite nonzero
variance. Small-step c=0 flow stops there, including saddles. A finite nonlinear
overlap fit may jump elsewhere; stationarity is only necessary for a selected
finite-map fixed point. In a LINEAR subspace an exact overlap fit is the
normalized orthogonal projection (global optimum, certificate). Its Ritz
ground vector is exactly fixed by every nonzero projected c=0 target.

Numerical contract: two small linear-in-state forms, one a correlator span,
one a projected pair product with one variable pair bond. A determinant is
affine in that bond on every spin configuration, so the latter is also a
certifiable linear span. Compare global projection with a deliberately
underrelaxed fit, recording every round, sign changes, tangent fraction,
exact finite-step energy decomposition, D, I and kept share.

## Q2: growth criteria and their limits

Remove the old tangent and psi from candidate derivative columns Z to get W.
Let g_var=2*r. At common small physical step radius epsilon, the best new
direction lowers E by epsilon*||P_W*g_var||+O(epsilon^2). The squared score
is g_var.T P_W g_var, invariant under nonsingular reparameterization. This
is an exact first-order trust-region statement. It does NOT order fully
reoptimized nonlinear minima. Positive local Hessian gives a second-order
estimate g.T B^-1 g/2; with old parameters relaxed use the Schur complement.
For a genuinely linear enlarged span, its lowest Ritz eigenvalue gives the
exact globally reoptimized variational gain, stronger than a tangent score.

Within a nonzero-guide sign chamber, write lambda=E_FN, phi its normalized
simple ground vector, C the signed off-diagonal matrix of sign-violating
edges. The Hellmann-Feynman log-amplitude derivative is

    gamma = psi*(C@(phi^2/psi)) - phi^2*(C@psi/psi), sum(gamma)=0.

The physical state gradient is g_FN=gamma/psi. Replace g_var by g_FN in the
same trust-region criterion. This needs the FN state (pure phi^2), not only
local energies or mixed walkers. At zeros/sign crossings differentiability
and this ranking are not asserted; rebuild the FN graph for every candidate.

Identity initialization can be singular. A real, spin-flip-even RBM hidden
unit cosh(w.sigma) has zero ordinary derivative at w=0 but nonzero quadratic
directions psi*(v.sigma)^2/2. A zero gradient score is not a no-growth theorem.
An additive lambda*P(f) at lambda=0 has dormant internal f: choose or optimize
the seed f before ranking its coefficient direction. Backflow can similarly
have redundant first-order columns after symmetry projection.

Nested global minimization (or incumbent-preserving acceptance) is monotone
for the objective minimized. Evar monotonicity does not imply FN monotonicity.
FN minimization is monotone for FN, with no Evar guarantee. Greedy growth stops
at dictionary-stationarity, a local obstruction, or the actual ground state;
zero first derivatives at singular embeddings need not mean stationarity
against finite pieces. Only a complete, effective dictionary and convergence
assumptions support eventual exactness.

Numerical contract: at one common PP Ritz endpoint, rank longer-range Jastrow,
plaquette, one RBM hidden unit, second PP, site-dependent backflow, and explicit
Lanczos. Specify the finite family for each; reoptimize every active parameter
separately for Evar and FN, retaining the incumbent. Report both energies at
both endpoints, derivative scores, rank agreements, numerical convergence and
global-versus-local certificates. No finite-size ordering is presumed.

## Q3: factor versus FN descent

Specify the previously used factor precisely: K=-sum_kept Hxy*psi_y/psi_x>0,
V=sum_sf Hxy*psi_y/psi_x, d=Hxx+V-lambda=K+EL-lambda, j=K/d, f=j^c.
It is the one-sweep Jacobi amplitude ratio with E'=lambda. The target is
f*(1-tau*(EL-E))*psi; optimize tau on its full two-dimensional Ritz span,
allowing tau>=0 and tau=infinity. Compare prescribed positive c and selection
including c=0. Positivity of d and K is checked, never assumed at guide zeros.

For relative target w, the ordinary overlap force is b=Cov_(psi^2)(O,w).
Its FN slope is grad(lambda).T S^+ b: no sign theorem. At a variational
minimum, Cov(O,EL)=0 does not make this expression negative. Even a downhill
full-space factor can project uphill in the restricted form.

A correct FN-directed copy target is

    t_eta = psi - eta*(gamma/psi),
    equivalently w_eta=1-eta*gamma/psi^2.

The infinitesimal overlap-refit direction is -S^+ grad(lambda); hence
d lambda/d eta=-grad(lambda).T S^+ grad(lambda)<=0. Its fixed-point equation
is O.T gamma=0, exactly FN stationarity, conditional on regularity and a
nondegenerate tangent metric. This means stationary point, NOT a global FN
minimum. Finite steps need an FN line search. Using the converged FN state
to obtain gamma is valid; simply copying phi or a Jacobi ratio is a different
equation. Replacing phi^2 by an approximate Jacobi density biases that equation.

Numerical contract: same two endpoints, ordinary positive-c proposals,
direct exact-HF descent, FN-target overlap descent, and growth ranked by FN.
Compare endpoint energies, force zeros and paths. Validate the HF gradient
by centered differences inside a chamber; independently verify full-space
HFN*psi=H*psi, eigen residuals and E0<=EFN<=Evar. A deliberately broken force
and truncated-fit control must fail their corresponding assertions.

## What this cannot establish

No proof that either nonlinear optimizer found a global minimum, no 8x8
finite-gain ranking, no scalability demonstration, no statistical error bars,
and no unique diagnosis of the supplied 8x8 rounds. CPU-only exact sums on
12870 states (symmetry reduction allowed); no cluster or external model jobs.
