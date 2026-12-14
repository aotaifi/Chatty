# Independent assessment, before reading item 57

Written 2026-12-11. This file records my answer before reading the lead's item 57 or anything in `item57_toy/`. I have read the requested tried-idea rows and PLAN passages. Numerical checks below are predictions to verify, not results. The completed answer will be `ANSWER_alternatives.md`.

## Judgment

I would pursue one tightly bounded repair of the determinant-sum copy: replace the old-reference Born-only design by an amplitude envelope that covers the candidate's individual terms as well as the target, with correct importance weighting. This changes the demonstrated failure term, the fourth moment of the ratio. It does not solve approximation of later corrections. The first test should be the existing plain K-to-sum fit, not a new loop campaign. If repaired statistical coverage still cannot retain the next fixed-node gain at fixed T and competitive total cost, stop extending that implementation.

My provisional ranking for expected practical fixed-node improvement per total cost is direct variational optimisation of the same class, then the repaired copy, then a stored fixed-node projection, then direct fixed-node differentiation. This is a judgment under missing timings, not a measured ranking. If the class is already variationally stationary, the first route has little remaining local gain and the repaired copy becomes the scientifically useful discriminating test. I would retain repeated copy as a falsifiable objective, not yet replace it by direct fixed-node optimisation: the latter has a known pure-estimator bottleneck. A small-step exact copy in the same smooth class is already projected imaginary-time evolution, hence essentially natural-gradient VMC; its novelty must lie in finite steps, different accessible minima, or a more favourable cost, not in that limit.

## D-A: cover amplitudes that the fitted state can put in the tails

For real target t and candidate c=sum_j u_j, define an unnormalised envelope

    h(x)=t(x)^2 + sum_j u_j(x)^2, q(x)=h(x)/Z_h.

At a fixed candidate, Cauchy-Schwarz gives `(c-t)^2/h <= T+1`. The Gram entries `t^2/h`, `u_i u_j/h` are also bounded. One can reconstruct the scale-invariant fidelity from averages of `tc/h`, `t^2/h`, `c^2/h`; the unknown Z_h cancels. In particular

    I = 1 - <tc/h>_q^2 / (<t^2/h>_q <c^2/h>_q).

The averages are unbiased for integrals divided by Z_h; this ratio is consistent, not exactly unbiased at finite sample size. Bounds on individual integrands do not alone give a useful *relative* error when overlaps or normalising means are tiny, and do not imply rapid Markov-chain mixing. For iid samples bounded-observable concentration is Hoeffding; for Markov samples an autocorrelation/mixing assumption is additionally needed. This is defensive importance sampling (Hesterberg), plus Cauchy-Schwarz, not a change of target norm.

For optimisation freeze h during a fit block and differentiate only the desired weighted integral, e.g. `sum 2(c_theta-t) partial_theta c_theta/h`; do not differentiate h as though the sample law were fixed if h actually follows theta. The displayed uniform bound holds for the candidate used to build h, or for subsequent candidates controlled by the envelope. Arbitrary nonlinear parameter moves can escape it. A fixed sum of old terms is not a permanent guarantee for all future determinants. An envelope `t^2+c^2` suffices to validate that particular candidate, but the component envelope sees individual terms hidden by cancellations. Candidate coverage, not indiscriminate flattening at every small t, is the essential condition. A proposal proportional only to t^2 cannot fix F3.

Plain K-to-sum fitting needs K and all terms at one row: roughly two state evaluations if their costs were equal. In fact full-symmetry sums cost more than K; count that separately. A loop target t=(1+alpha(H-E))psi costs d+1 stored-state amplitudes, where d is the number of antiparallel exchange bonds, plus one candidate evaluation. Evaluating the envelope at every Metropolis proposal also costs d+2, not just at accepted labelled rows. Offline target caching can amortise labels over optimisation iterations, but cannot make fresh sampling free. This is a reason to do the plain-fit diagnosis first.

This removes the specific reference-node variance catastrophe for a fixed tested candidate, including exact reference zeros if h has support there. It leaves function-class approximation, conditioning and optimisation errors, and the absence of a general fidelity-to-fixed-node-energy bound. A rare candidate lobe disconnected under the sampler remains a problem even with a correct density.

Cheapest falsification: use the archived T1/T3 term rows and K amplitudes to quantify which tail contributions the envelope would cover; those old rows cannot certify unseen support. On a fully enumerated 4x4 construct a nearly-zero reference row and a finite candidate error there. Predict a divergent-as-reference-goes-to-zero Born fourth moment but bounded envelope observables. Then a proper independent-envelope plain-fit result, if eventually authorised, must remove the T3 train/validation discrepancy before any loop conclusion. The current task runs no production fit.

Relation to record: a variant of old node-aware sampling and the determinant-sum fit, not a new ansatz. Unlike PLAN 478's amplitude-decade selection and floor, the proposed term is the proposal denominator and support, with exact reweighting to the amplitude norm. It does not revive log-amplitude fitting or claim that all copy loss lives near nodes. PLAN 480's bulk residual remains relevant. C12-C13/C16's storage limits survive; P10 changes evaluation cost, not this statistical issue.

## D-B: what fixed-node dynamics actually adds

Let g=s a be a nonzero real guide, a>0, S=diag(s), and Hs=S H S. Write t_xy=Hs_xy for x!=y and B={unordered edges with t_xy>0}. In this gauge the fixed-node operator is

    F_xy=t_xy for t_xy<0; F_xy=0 for t_xy>0;
    F_xx=H_xx+sum_{y:t_xy>0} t_xy a_y/a_x.

Let D=F-Hs. For any v,

    v^T D v = sum_{B} t_xy a_x a_y (v_x/a_x-v_y/a_y)^2 >=0,
    D a=0, F a=Hs a.

The ten Haaf bound follows: `E0 <= EFN[g] <= Evar[g]`.

(i) The stated exact loop is `prod_j[1+alpha_j(H-E_j)]g`, a polynomial of degree at most k in H. Adaptive/free scalar steps do not change containment in K_k=span(g,Hg,...,H^k g). Rayleigh-Ritz Lanczos minimises Evar in this entire space. Real factored loops need not span every polynomial. Consequently the exact loop cannot beat exact Lanczos in Evar at equal degree. There is no corresponding ordering theorem for EFN; evaluating EFN on a polynomial does not change the polynomial. A copy can leave K_k, usefully or harmfully, but that is a different mechanism.

(ii) With the fixed guide held fixed,

    F^2 a = Hs^2 a + D Hs a,
    w_perp = (1-P_{span(a,Hs a,Hs^2 a)}) D Hs a.

This is the first *possible* outside direction; it can vanish in special cases. In `exp(-tau F)a` it enters at second order. Positivity of the semigroup for a stoquastic F preserves a's signs in the original gauge. An individual outside direction is not itself positivity preserving; an unrestricted extrapolation along it can flip signs but is no longer guaranteed FN projection. A later physical-H step on the projected guide can change signs. Merely grading the original loop by EFN creates none of these directions.

(iii) Assume fixed signs, no zero amplitudes, a nondegenerate normalised ground vector u>0 of F. Hellmann-Feynman gives

    partial EFN / partial log a_z
      = sum_{y:t_zy>0} t_zy [(a_z/a_y)u_y^2-(a_y/a_z)u_z^2].

For a parameter theta with O_i=partial_i log a,

    partial_i EFN
      = E_{u^2}[ sum_{y:t_xy>0} t_xy a_y/a_x (O_i(y)-O_i(x)) ].

Scale invariance requires the sum over z of the full log-amplitude gradient to vanish. The pure law u^2 is crucial; ordinary importance-sampled walkers have mixed law a*u. Using them without a pure correction changes the force. Guide zeros and changing sign domains require separate treatment, not this derivative. FN on a lattice depends on amplitudes as well as signs.

The operator supplies mathematically distinct directions, but no cheap amplitude oracle for its projected ground state. Its mixed samples alone are not labels u(x). Storing that state brings back approximation plus statistical coverage. Fully projecting a guide and using the resulting state as the next guide has exact monotonicity:

    EFN[S u] <= Evar[S u] = EFN[g]-u^T D u <= EFN[g].

This is a variational certificate, not a certificate for an approximate copied state. Exact fixed-sign self-consistency at a strictly positive interior point implies a true H eigenvector; it need not exist in every sign sector, and boundary limits are possible.

One can instead minimise EFN directly in the class using the force above, or use its exact MM surrogate

    Q(a'|a)=u(a)^T F[a'] u(a),
    EFN[a'] <= Q(a'|a), Q(a|a)=EFN[a].

Only the sign-violating diagonal changes. Thus a decrease in the *exact* surrogate certifies FN descent for fixed signs. In free log-amplitudes Q is a sum of exponentials and convex; a nonlinear ansatz need not make it convex. This is majorisation-minimisation (Hunter-Lange), but the estimator still needs pure u^2 and potentially large ratios. It is an alternate formulation of C15/E1-E2 and PLAN's edge objective, not an unexplored cure for their noise.

Cost: frozen-guide FN walking has the same d-amplitude evaluation cost per transition as ordinary grading. Projecting enough to identify u costs a projection time and population not fixed by N alone. A full force vector per pure row needs up to d blocked-neighbour amplitude derivatives, versus one central derivative for ordinary VMC, plus forward walking or another pure estimator. These costs and the C15/E2 signal-to-noise evidence are why I rank direct FN optimisation last for now. Exact4x4 should verify D a=0, the positive edge quadratic, F^2 identity, outside-Krylov norm, gradient finite differences, sign preservation, and the descent inequalities. These identities are the prediction; usefulness at8x8 is not implied by their verification.

Relation to tried ideas: the projection-and-copy route is C12-C13/C17's SHDMC family. Hop-aware variants are C14; they already met a two-hop cost. Direct differentiation/MM is C15/E1-E2 with no demonstrated variance improvement. P7 says the dominant useful correction in one6x6 case was already local-energy-like; outside-Krylov existence does not show that the extra piece is worth computing. G2 provides a direct variational comparator, not evidence that FN forces are affordable. P10's determinant identities may reduce some raw costs only for plain pair products.

## My additional alternative: optimise the fixed-cost class directly

This is the nonlinear Rayleigh-Ritz problem `min_theta E(theta)=<c,Hc>/<c,c>`. Sample p_theta=c^2/Z, use local energy EL=Hc/c and the unbiased population covariance identity

    partial_i E=2 E_p[(EL-E)(O_i-<O_i>)].

Finite sample products require the usual covariance correction or consistent estimation. For a smooth manifold the least-squares infinitesimal imaginary-time copy has metric G_ij=Cov(O_i,O_j), and

    G theta_dot=-Cov(O,EL)=-grad E/2,
    dE/dtau=-2 Cov(O,EL)^T G^+ Cov(O,EL) <=0.

Assume exact expectations, a smooth fixed-support chart, and an appropriate tangent projection; a finite noisy step is not covered. This is Dirac-Frenkel/McLachlan projection and natural-gradient optimisation; finite steps can leave this equivalence. Rayleigh-Ritz bounds E below by E0 and EFN above by Evar, but a decrease in Evar alone does not ensure a decrease in EFN. At a class optimum the local projected flow stops. A compressed finite step might still move to a better basin; it has to demonstrate that advantage.

This avoids both *copy* failures by avoiding a target-copy regression. It leaves variational representability, near-node local-energy/gradient statistics, optimisation difficulty and objective mismatch with EFN. It is not a theorem that VMC sampling always has good variance. Local-energy variance is finite for a finite nonzero state and equals ||(H-E)c||^2/||c||^2, whereas derivative estimators can still be ill-conditioned near zeros.

One energy row costs d+1 amplitudes, one central reverse derivative, plus sampling; its local-energy labels change with theta. Contrast copied targets reusable over many fitting epochs. After training the stored guide still costs d per FN step. On exact4x4 a restricted linear class can verify its Ritz optimum and tangent-stationarity equivalence. Stored6x6 fixed5/direct-ground-state-fit data distinguish representability from energy-optimiser success; they are not interchangeable. This is G2's established route and C12's zero-fidelity-gradient result, not a new architecture.

## Cost ledger and decision rule

One amplitude evaluation A means the complete stored guide at one configuration. All 4N bonds are examined; only d antiparallel ones need distinct exchanged amplitudes. Use d≈2N only as a rough estimate, not a measured count. Thus at N=64/100: d≈128/200, bound256/400. A Metropolis proposal costs1A; N proposals make a sweep. A GFMC transition evaluating all rates costs d A if the central amplitude is cached; a branch-only event with cached rates is cheaper. Gradients, correlations and population/projection work must be added.

An uncached p=1 polynomial amplitude costs at most 1+d calls, p=2 at most 1+d+d^2; a full FN rate step on those uncompressed guides costs d times that. Using d=128/200 gives p1 amplitudes129/201 and steps16512/40200; p2 amplitudes16513/40201 and steps2113664/8040200. These are tree-count estimates, not actual timings or lower bounds: neighbour overlap, determinant updates, batching and specialised implementations matter greatly. Existing P10 and C14 numbers demonstrate that. Full symmetry has16N images:1024/1600 at8x8/10x10, times T determinants per evaluation. Thus fixed T is essential to fixed cost.

Compare at matched total work `setup+training+target labels+sampling+FN grading to equal precision`, from the same start, against p1/p2 and the same class trained directly. Count any final p1/p2 correction on a copied state too. For a retained guide evaluated many times there is a possible amortisation advantage; for a single expensive training round there may be none. No present record supplies all terms at10x10, so a numerical gain/hour ranking would be invented.

The repeated-copy separator remains eta_k=copy FN penalty/exact-round FN gain, defined only for positive exact gain. Accumulation needs a persistently useful `(1-eta_k)Delta_k` at fixed evaluation cost, and its cumulative gain/work must exceed both controls. Bounded regression observables do not imply eta<1. My abandonment condition is that statistical coverage is demonstrably controlled but eta reaches/exceeds1 on the next useful correction, or the end-to-end fixed-cost frontier loses to both controls. That rejects this implementation; it does not prove a universal impossibility for every fixed-cost class.
