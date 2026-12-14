# Independent derivation review (questions 1–4)

All differential claims are inside one nonzero sign cell, with a simple FN eigenvalue and connected kept graph. Sign changes require passing through zeros, where these formulas need not extend smoothly. Put `p=psi^2/||psi||^2`, `u=ln a`, `lambda=E_FN`, and normalize the FN ground state `phi` to one. In the sign gauge write `H=D0-B+Q`, with symmetric nonnegative kept `B` and sf `Q`; `A=H_FN=diag(D)-B`, `D=D0+Qa/a`, `K=Ba/a`, and `E_L=D-K`. The ratio is real and positive for `E'=lambda` because `D_x>lambda`; `E'=E_var` lacks that guarantee.

## Exact FN gradient and exact FN replacement

The positive-semidefinite correction has quadratic form

\[
\langle v,(H_{FN}[\psi]-H)v\rangle
=\sum_{\{x,y\}\in sf}H_{xy}\psi_x\psi_y
\left({v_x\over\psi_x}-{v_y\over\psi_y}\right)^2.
\]

Consequently, for `phi=GS(H_FN[psi])`,

\[
E_{FN}[\phi]\le E_{var}[\phi]\le E_{FN}[\psi]\le E_{var}[\psi].
\]

Thus exact replacement decreases both named energies, including finite steps. An interior fixed point satisfies `H psi=lambda psi`. Conversely any nonzero physical eigenstate is the PF ground state of its own FN operator within the assumed connected sign cell, so this is not a guarantee of the physical ground state across sign cells.

Hellmann–Feynman gives the exact log-amplitude covector

\[
G_x={\partial\lambda\over\partial u_x}
=\sum_{y:sf}H_{xy}\left(\phi_y^2{\psi_x\over\psi_y}-\phi_x^2{\psi_y\over\psi_x}\right),
\qquad
\partial_{\theta_k}\lambda=\sum_xG_xO_k(x).
\]

Equivalently, writing `rho_x=phi_x/psi_x`,

\[
d\lambda=\sum_{\{x,y\}\in sf}H_{xy}\psi_x\psi_y
(\rho_x^2-\rho_y^2)(du_y-du_x).
\]

This lives on sf bonds only, vanishes on configurations incident to no sf bond, and has `sum G=0`. Full-guide stationarity means `rho^2` is constant on every connected component of the sf graph, by the weighted graph-Laplacian identity. It need not make the guide itself the FN ground state. Parametric stationarity is only `O^T G=0`.

## c=0

For unprojected Euler projection, with `R=E_L-E`, `V=<R^2>`, and centered third spectral moment `m3=<psi|(H-E)^3|psi>/||psi||^2`,

\[
E_{var}[(1-\tau R)\psi]-E
={-2\tau V+\tau^2m_3\over1+\tau^2V}.
\]

This is negative for sufficiently small positive tau, and nonpositive for a global variational line minimization that includes tau=0. It is not a general FN-descent statement. In a class, `v=<O_centered R>`, `S=<O_centered O_centered^T>`, and

\[
d\theta=-\tau S^+v,\qquad dE=-2\tau v^TS^+v\le0.
\]

For positive tau, local fixed points are variational stationary points, provided the old point is indeed the selected overlap maximum. For tau=0 every point is fixed. Finite overlap projection onto an arbitrary nonlinear class has no general energy-descent theorem: target improvement is insufficient. Stationarity of the overlap alone is necessary, not sufficient for global maximization.

## c>0 and the meaning of “a functional”

At a nonzero-overlap fixed point the necessary exact condition is `Cov_p(O,w)=0`, plus the maximum/selection condition for the overlap fit. This is neither variational nor FN stationarity in general. Let `b=Cov_p(O,w)` and use the stated small-step direction `dtheta=S^+ b`; then

\[
dE_{FN}=\nabla_\theta E_{FN}^{T}S^+b,
\]

which has no universal sign, including at a strict variational optimum. At such an optimum a nonzero stored direction increases `E_var` at quadratic order if its Hessian is positive; that alone refutes variational monotonicity of the projected rule.

For **E'=E**, write `r=K/(K+R)` and

\[
w-1=-h_xR_x,\qquad h_x=\tau r_x^c+{1-r_x^c\over R_x}>0
\]

(the quotient has its continuous value `c/K` at zero). The unprojected infinitesimal motion has `dE=-2< h R^2 ><=0`. Projection in the usual `p` metric can destroy this sign. A finite unprojected step can overshoot, and the denominator can fail to be positive.

For **E'=lambda**, put `z=E_L-lambda`, `delta=E-lambda>=0`, `A0=1+tau delta`. Then

\[
w=A_0-h_xz_x,\qquad h_x=\tau r_x^c+A_0{1-r_x^c\over z_x}>0.
\]

The normalization offset prevents the preceding variational argument. Explicit counterexamples below show that even unprojected infinitesimal motion can increase either named energy. Unprojected interior fixed points nevertheless have constant `E_L`: constancy of `w` forces all `z_x` to have one sign unless they all vanish, whereas the PF/Collatz bound says `min E_L<=lambda<=max E_L`.

There is **no universal strict Lyapunov for all allowed finite maps**: for `H=[[0,-1],[-1,2]]`, `c=1,tau=0,E'=lambda`, the map has a nontrivial exact two-cycle. With initial normalized amplitude `(1,1)`, `E_var` alternates between `0` and `-0.2761423749153968`; the return error is `1.1e-16`. Do not overstate this as a theorem excluding every possible local Lyapunov for every infinitesimal field. Nonzero curl or failure of a gradient representation does not prove that stronger claim. The defensible general conclusion is that neither `E_var` nor `E_FN` supplies the requested universal monotonic principle for the projected c>0 rule.

## Weighting and certificates

For `E'=E`, use the **ordinary projective fit with weight** `q proportional to p/h`. Its tangent force is `-<p O_centered R>/Z=-grad E_var/(2Z)`, while its covariance metric is positive. Thus the modified small-step rule descends **E_var**, and rests at its stationary points; it does not optimize `E_FN`.

For `E'=lambda`, ordinary q-projective centering leaves the term `delta(<O>_p-<O>_q)` and weighting alone does not establish descent. One valid variant is to rescale the target ray by `1/A0`, fix the wavefunction's **physical** norm, use tangent `O-<O>_p`, and minimize weighted squared error with weight `q=p A0/h`. Its force is exactly `-grad E_var/2`, with a positive weighted metric. This changes the normalization convention as well as weighting. There is no generic replacement of the fit distribution by mixed FN walkers that turns the supplied target into the HF gradient.

Comparing only `E_var(old guide)` and `E_var(stored guide)` cannot certify an FN improvement. If `phi_old` is the exact old FN state, the variational-only sufficient condition

\[
E_{var}[\psi_{stored}]<E_{var}[\phi_{old}]
\]

implies FN improvement by the chain above. The easier condition `E_var[stored]<E_FN[old]` also certifies it but uses an FN energy. A generic Lanczos variational upper bound cannot replace `E_var[phi_old]`, because it need not lie below the old FN energy.

## Reproducible counterexamples and scope

`theory_counterexamples.py` uses a fixed random seed to choose finite matrices and then evaluates everything by exact dense sums/eigensolves. Full matrices, guides, tangent vectors, gradients, and finite differences are in `theory_counterexamples.json`; `theory_counterexamples.out` summarizes them. These are counterexamples to universal algebraic claims, not measurements of the requested Heisenberg system.

* A one-parameter positive class `a(theta)=a(0) exp(theta*u)` has `E_var'(0)=0`, `E_var''(0)=1.4153740907`, and for `c=1,tau=0,E'=lambda`, `dtheta=0.1327677102`, `lambda'(0)=0.2063333348`, hence `d lambda=+0.0273944044`.
* A second such local optimum has positive Hessian `4.0075148299` and `d lambda=-0.00121992475`.
* Unprojected `r-1` can increase `E_FN` by `+0.0176422686` per infinitesimal step; unprojected `log r` can increase it by `+0.0670637512`.
* An unprojected `log r` example increases `E_var` by `+0.0170176491`. `theory_jacobi_search.py/.json/.out` gives an unprojected `r-1` example with increase `+0.5143141665`.
* Independent centered differences verify the HF derivative within `6e-10` for the first collection. The exact two-cycle is also included there.

For scalable FN optimization, the exact diagonal-observable estimator is

\[
\partial_{\theta_k}\lambda=\left\langle\sum_{y:sf}H_{xy}{\psi_y\over\psi_x}(O_k(y)-O_k(x))\right\rangle_{\phi^2}.
\]

It needs one-exchange guide/derivative evaluations, but **pure** FN weights, not the usual mixed `phi psi` walkers without correction. Forward walking or another justified pure estimator plus a positive metric gives an FN-gradient method. Parameter/sign crossings and sampling errors require fresh FN comparisons; the formula itself does not make them monotonic.
