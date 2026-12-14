**Independent second opinion: what fails when a loop state is copied**

2026-12-11. The two ideas are **failure to approximate the next correction in the available class** and **failure of finite Born samples to constrain errors near the reference state's small amplitudes**. They are mathematically separable. The data establish the second mechanism in F3; they establish a poor fit in F1, but do not yet establish its irreducible cause. Neither is a general impossibility theorem for repeated copying at fixed evaluation cost.

I recorded [the independent diagnosis](INDEPENDENT_DIAGNOSIS.md) after inspecting the raw results and before opening the lead's items 52–56 and `STORAGE_PROBLEM.md`. Result-tag searches in `delta_today.md` did expose contemporaneous interpretations, so this was not completely blinded. The comparison with the lead appears after Q3. No new method is proposed here.

**Q1. Mechanism, equations, and predictions on existing data**

Use real states, the configuration-space inner product, and $q_\psi(x)=\psi(x)^2/\Vert \psi\Vert ^2$. Write the exact next target as

$$
t=A\psi,\qquad A=I+\alpha(H-E),\qquad
d^*(x)=\alpha(E_{\rm loc}[\psi](x)-E),\qquad t=\psi(1+d^*).
\tag{1}
$$

An equality involving a ratio is initially restricted to the reference's nonzero support. Exact zeros require separate treatment below.

**F1: the new term is a commutator; the failing term would be its unrepresented part.** Let $b$ be the original base and the first stored state be $\psi_1=b f$, with $f=1+d_1$. Direct algebra gives

$$
\begin{aligned}
E_{\rm loc}[bf](x)&=E_{\rm loc}[b](x)+\frac{C_b[f](x)}{f(x)},\\
C_b[f](x)&=\sum_yH_{xy}\frac{b(y)}{b(x)}[f(y)-f(x)]
          =\frac{[H,M_f]b(x)}{b(x)},\\
d_2^*(x)&=\alpha_2(E_{\rm loc}[b](x)-E_2)
               +\underbrace{\alpha_2 C_b[f](x)/f(x)}_{v_2(x)}.
\end{aligned}
\tag{2}
$$

Here $M_f$ multiplies amplitudes by $f$. Round 1 has no $C_b[f]$ term: its correction is a linear combination of the base's local-energy inputs. Round 2 requires the previous fitted correction **at neighbours**, and division by its value at the current configuration. Those neighbouring corrections generally involve base quantities two exchanges away. This explains why a successful first fit need not imply a successful second fit.

However, **dependence on two exchanges does not prove that one-exchange inputs cannot represent the answer**. The saved [fit brief](/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/round2/fit/ANALYSIS_BRIEF.md) explicitly says “spins + B_0 one-hop ratios.” The full spin configuration already identifies $x$. There is no missing-information theorem here. There may be a finite-complexity approximation barrier, a training barrier, or a statistical barrier.

For a fixed linear correction space $V$, with $q_1=q_{\psi_1}$, the precise approximation statement is

$$
\min_{d\in V}\|d-d_2^*\|_{q_1}^2
 =\|(I-P_V)d_2^*\|_{q_1}^2
 =\|(I-P_V)v_2\|_{q_1}^2,
\tag{3}
$$

where the last equality requires the first term of (2) to belong to $V$. For a nonlinear network, replace the left side by the best error over that class; a tangent-space projection describes only small parameter changes. It is not a lower bound against all finite nonlinear moves.

The named candidate failure term is therefore **the component of $v_2$ that the class cannot approximate**, not “two hops” by itself. Whether that term is large for the actual 14,741-parameter network remains unmeasured.

There is a second way the first copy can make this new term difficult. If an exact first target is $u$ and its copy is $u+\delta$, then

$$
E_{\rm loc}[u+\delta](x)-E_{\rm loc}[u](x)
=\frac{(H\delta)(x)-E_{\rm loc}[u](x)\delta(x)}{u(x)+\delta(x)}.
\tag{4}
$$

Thus a small amplitude error need not give a small next local-energy error. The numerator tests errors across neighbours; the denominator magnifies errors near the copied state's small amplitudes. **An increased absolute second-round residual can reflect an unrepresented physical correction, correction of the first copy's errors, or both.** F1 alone does not distinguish these.

What the raw F1 files actually establish:

| Quantity | Round 1, supplied result | Round 2, raw result |
|---|---:|---:|
| Held-out target RMS | about 0.077 | 0.0253014 |
| Held-out residual RMS | about 0.008 | 0.0220259 |
| Relative residual | 0.106 | 0.870541 |
| Training residual RMS | not rechecked here | 0.0169452 |

The second-round training target RMS is 0.02313, so its training relative residual is about 0.733. The recorded regularisation variants give held-out ratios 0.871–0.921. The absolute residual has grown by roughly 2.8, while the target shrank by roughly 3.0: a shrinking denominator alone is excluded. But the train/held-out gap is also substantial, and four regularisation runs do not establish the class minimum.

**Provenance correction:** the reported “kept ~0.24” is $1-0.870541^2=0.24216$, a prediction from the correction residual. It is not a measured variational or fixed-node retained gain. The round-2 copy was stopped before grading. Even an exact least-squares norm-capture fraction is not generally an energy-capture fraction. F2 supplies a direct counterexample below.

Quantitative checks of this diagnosis on stored data, without changing the method:

1. **Separate the two terms in (2).** On saved rows, form $v_2=d_2^*-\alpha_2(E_{\rm loc}[b]-E_2)$. A noiseless linear-space closure explanation predicts exactly (3), including the cross terms, not merely a correlation between residual and $v_2$. For the network's saved Jacobian, the same computation gives a local tangent diagnostic. Even an accurately measured population error of one fitted member only upper-bounds the class's best population error; empirical error adds sampling uncertainty.
2. **Locate the residual's mass.** For saved weights $w_i$, prediction errors $e_i=d_{2,i}-d^*_{2,i}$, and a set $B$ of small-$\vert f\vert $ or small-$\vert \psi_1\vert $ rows, compute $\sum_{i\in B}w_ie_i^2/\sum_iw_ie_i^2$. If the F3-type mechanism dominates F1, this fraction must be large in the rare tail. If most error survives in typical rows, that mechanism cannot explain most of F1. The recorded weight ESS of 99.9% measures concentration of $w_i$, **not** of $w_ie_i^2$; it does not settle this question.
3. **Test error propagation, not just error size.** For a stored amplitude residual $\delta$, fixed $\alpha,E$, and $m_j=\langle\delta\vert (H-E)^j\vert \delta\rangle/\Vert \delta\Vert ^2$,
   $$
   \frac{\|A\delta\|^2}{\|\delta\|^2}=1+2\alpha m_1+\alpha^2m_2.
   \tag{5}
   $$
   A spectral component at energy offset $\Delta$ is amplified in norm when $\vert 1+\alpha\Delta\vert >1$. At the recorded $\alpha_2=-0.0968953$, the positive-offset threshold is $\Delta>20.64J_1$. The actual residual spectrum is required; “network noise is high energy” is not a measurement. Reoptimising $\alpha,E$ and normalising the state introduce additional terms, so (5) is a fixed-operator diagnostic, not a complete adaptive-loop stability theorem.

**F3: the failure is an empirical fit with uncontrolled rare directions, followed by unstable importance-weighted assessment.** Set $q=K^2/Z_K$, $S=\psi_T$, $r=S/K$, and $c=\mathbb E_q r$. On full support, with nonzero overlap for the normalised loss,

$$
\operatorname{Var}_q(r)=\frac{\|S-cK\|^2}{Z_K},\qquad
\mathcal L=\frac{\operatorname{Var}_q(r)}{|\mathbb E_qr|^2},\qquad
\mathcal I=1-\frac{|\langle K,S\rangle|^2}{\|K\|^2\|S\|^2}
           =\frac{\mathcal L}{1+\mathcal L}.
\tag{6}
$$

The **population** ratio loss is a regular amplitude-space discrepancy after choosing scale. Its denominator cancels against Born probability. The dangerous denominator survives in its sampling fluctuations:

$$
\begin{aligned}
\operatorname{Var}(\widehat{\mathbb E_q r^2})
 &=\frac1n\left[\underbrace{\frac1{Z_K}\sum_x\frac{S(x)^4}{K(x)^2}}_{\mathbb E_qr^4}
                 -(\mathbb E_qr^2)^2\right],\\
\mathbb E_q[(r-c)^4]
 &=\frac1{Z_K}\sum_x\frac{[S(x)-cK(x)]^4}{K(x)^2}.
\end{aligned}
\tag{7}
$$

These are iid variance formulas; chain correlations require the corresponding long-run covariance. The named term is **the fourth moment divided by the reference probability**, large where the fitted state or its error does not share $K$'s small amplitude. A local least-squares normal matrix contains terms $\mathbb E_q[J_aJ_b]$, with $J_a=\partial_{\theta_a}S/K$. Removing the scale direction modifies this matrix but does not generally remove rare directions with substantial population norm and tiny empirical norm.

This is not evidence that $T=3$ lacks capacity. The $T=3$ family contains the $T=1$ state by setting two coefficients to zero; its best population fidelity cannot be worse. The observed worsening concerns the particular fitted state and the procedure selecting it. The data do not establish how many rare training points were individually fitted away.

I independently reconstructed the ratios from saved term amplitudes and the signed $K$ amplitudes. Both held-out infidelities and both ESS values reproduce the JSON results to numerical precision. Results are in [checks.json](checks.json):

| Held-out diagnostic, same 180,032 rows | $T=1$ | $T=3$ |
|---|---:|---:|
| Infidelity | 0.00573693 | 0.06184369 |
| $\widehat\rho=\overline{r^4}/\overline{r^2}^2=n/\mathrm{ESS}$ | 1.02767 | 119.46419 |
| Largest row's fraction of $\sum r_i^4$ | 0.49% | **90.02%** |
| Five largest-weight rows' fraction of $\sum r_i^2$ | 0.040% | 3.825% |
| Those five rows' fraction of $\sum(r_i/\bar r-1)^2$ | 6.02% | **60.59%** |
| Largest 100 rows' fraction of that residual | 16.93% | **86.16%** |
| Residual fraction at $\ln\vert K\vert <\mathrm{median}(\ln\vert K\vert )-8$ | 1.99% | **78.30%** |

This verifies the proposed location and moment mechanism. Typical-row inter-term cancellation is not the observed cause. Small aggregate cancellation statistics do not prove cancellation is absent everywhere, but it is unnecessary to explain this failure.

The five heaviest rows do **not** explain the entire 6% discrepancy: omitting them diagnostically still leaves infidelity 0.02534. This is a sensitivity calculation, not a corrected estimate or a proposed way to discard data. Nor is the sample ESS a reliable certificate of the population fourth moment: a single observation supplies 90% of the empirical value, and still rarer rows may be absent.

Further quantitative consequences of (7) are checkable on the saved rows: conditional on an added term staying finite as $K\to0$, its squared-ratio contribution grows as $\vert K\vert ^{-2}$, and its fourth-moment contribution as $\vert K\vert ^{-4}$. Directly binning the terms, residual and weights by $\vert K\vert $ distinguishes this from a cancellation mechanism. The table already confirms strong concentration in the predicted region. $T=1$ has neither comparable concentration nor the observed added-term excursions; this is a property of that fitted state, not a theorem about all one-term fits.

**The common nodal issue, and why it does not unify the diagnoses into one theorem.** On a formal smooth path through a simple zero, if $\psi(x)\sim at$ and $(H\psi)(x)\to b\ne0$,

$$
\frac{A\psi}{\psi}\sim\frac{\alpha b}{at},
\qquad A\psi\longrightarrow\alpha b.
\tag{8}
$$

The exact amplitude is finite; the correction ratio has a pole. In F1 this is a possible **target-coordinate** problem. In F3 no Hamiltonian step is involved: the **copy error relative to the sampling reference** supplies the numerator. The same small denominator can aggravate both, but F1 can fail with perfect population integration, whereas F3 can occur when the target is exactly in the class.

For a bounded multiplicative class $\vert f\vert \le M$, a genuine approximation bound is

$$
\inf_{|f|\le M}\|\psi f-t\|^2
\ \ge\ \sum_x\bigl(|t(x)|-M|\psi(x)|\bigr)_+^2.
\tag{9}
$$

At an exact zero, finite multipliers cannot create the nonzero amplitude $t(x)=\alpha(H\psi)(x)$. An additive class can create it, but a loss sampled only from $q_\psi$ misses that support. These are distinct class and sampling obstructions. They vanish on a zero if $(H\psi)(x)=0$, as for a true eigenstate.

On a finite spin lattice, near-zero amplitudes are discrete numbers: **no literal infinite variance or universal nodal power law follows from F1–F3**. Under the additional continuum assumptions of a simple codimension-one zero and a nonvanishing error numerator, $q\sim t^2$, $r\sim t^{-1}$, hence $\Pr_q(\vert r\vert >R)\sim R^{-3}$: the second moment exists and the fourth does not. This is an explanatory limiting model, not an established exponent for these lattice data. The older log-amplitude failure is related through $\delta\log\vert \psi\vert \simeq\delta\psi/\psi$, but changing the metric to log error and estimating an amplitude metric with rare Born rows are not the same mathematical failure.

**Why F2 succeeds, and what “shows neither” overstates.**

* The five-term first-round representation is a special algebraic inclusion, verified in `ppsum_6x6/known.json`: residual squared relative to step squared $7.98\times10^{-24}$. It follows from the exchange form of $H$ and the symmetry-related bond classes, not generic ease of copying.
* The later fits can move all pairings and coefficients. They do not have the same finite correction class as F1. They demonstrably approximate these particular later targets well enough energetically. At fixed $T=5$, round 3 keeps **0.5944 by norm but 0.8504 by energy**. Approximation error is already substantial; there simply is no F1-like energy collapse in these three rounds.
* Train and validation losses remain close, and full-space grading independently confirms the good states. Thus a missed sampling tail cannot turn these particular successes into false positives. The fixed-$T=5$ round-3 FN error is $1.12752\times10^{-4}$ versus the exact-loop benchmark $1.19002\times10^{-4}$: comparable and slightly lower, not literally equal. Exact grading does not make the fitted functions nodally regular, nor does it mean the fits used all configurations.
* Direct ground-state fits give relative variational errors $8.89\times10^{-6}$ and $1.33\times10^{-5}$ at $T=5$, far below the round-3 copy's $1.56\times10^{-4}$. They establish that the class contains substantially better states. They do not prove that every intermediate loop target is easy, or determine the global class minimum.

F2 therefore excludes a universal second-round compression obstruction. It does **not** establish why the tail statistics differ with size. Different targets, representations, training histories and evaluation costs are confounded. A symmetry sum has 576 images per term at 6×6 and 1024 at 8×8; fixed $T$ across rounds is not equal cost to the small base-input head. There are insufficient matched data to attribute the difference uniquely to lattice size or to a low-energy residual spectrum.

**Q2. Which mathematical problem is this, and what has been established elsewhere?**

| Issue | Mathematical form | Where the obstruction belongs |
|---|---|---|
| F1 candidate: new correction outside the usable class | Best approximation of $A\psi$, or of $d^*$ in $L^2(q_\psi)$; normal component of $H\psi$ | Target **relative to a class**. The observed error also includes fitting and sampling error. |
| New amplitude at an old zero; large required ratio | Division by a function with prescribed zeros, equation (8); range/support bound (9) | Relative target and multiplicative/log coordinate, with a genuine class restriction if support or range is fixed. |
| F3: unseen rare directions | Empirical least squares with large leverage; importance sampling with large $\chi^2$ divergence | Fit/sampling/estimator stability for the selected state. The nested-class capacity argument goes in the opposite direction. |
| Repeated injection of errors | Inexact projected iteration, with propagated local errors | Interaction of the update's stability and the size/direction of copying errors. |

**Best approximation: Hilbert projection and conditional expectation.** For a closed linear subspace $V\subset L^2(q)$, the orthogonal projection is the unique least-squares minimiser, with

$$
\|d-v\|^2=\|(I-P_V)d\|^2+\|P_Vd-v\|^2.
\tag{10}
$$

If the restriction is actually “only functions of features $z$,” the minimiser is $\mathbb E[d\mid z]$ and its squared error is $\mathbb E\operatorname{Var}(d\mid z)$. This is the conditional-expectation projection theorem; see [University of Vienna, Theorem 4.9](https://www.mat.univie.ac.at/~mathias/Advanced_Probability.pdf#page=49). Here the features include the spins, so that information-loss lower bound is zero. A nonzero bound must use finite network complexity, imposed symmetry or another actual restriction. The theorem does not turn a tangent-space calculation into a global nonlinear impossibility result.

**Statistical approximation: stable sampled least squares.** For a fixed $m$-dimensional space with a population-orthonormal basis $\ell_j$, define its maximum leverage $K_m=\sup_x\sum_j\vert \ell_j(x)\vert ^2$. With $n$ iid samples, the empirical Gram matrix satisfies

$$
\Pr(\|G_n-I\|>\delta)
\le 2m\exp[-c_\delta n/K_m],\qquad
c_\delta=(1+\delta)\log(1+\delta)-\delta.
\tag{11}
$$

This is [Cohen–Davenport–Leviatan, Theorem 1](https://arxiv.org/pdf/1111.4422). Stable recovery depends on leverage as well as dimension; parameter count versus row count is insufficient. Applied to functions $\partial_\theta S/K$, it identifies precisely how small-$K$ directions threaten the fit. It is a conditional analogy for a fixed/local linear space: the actual nonlinear space is data-dependent and the rows are from chains, so its iid probability bound is not a numerical guarantee for these runs.

**Rare-event estimation: importance-sampling second-moment theory.** For $p=S^2/\Vert S\Vert ^2$ and $q=K^2/\Vert K\Vert ^2$,

$$
\rho=\mathbb E_q[(p/q)^2]
     =1+\chi^2(p\Vert  q)
     =\frac{\mathbb E_qr^4}{(\mathbb E_qr^2)^2}.
\tag{12}
$$

Assuming absolute continuity, finite $\rho$, iid proposals and $\vert h\vert \le1$, the self-normalised estimator has

$$
\mathbb E[(\widehat{\mathbb E_p h}-\mathbb E_p h)^2]\le4\rho/n.
\tag{13}
$$

This is [Agapiou–Papaspiliopoulos–Sanz-Alonso–Stuart, Theorem 2.1](https://arxiv.org/pdf/1511.06196). Its assumptions identify both exact-zero support failure and near-zero moment failure. Equation (7) gives the more direct variance formula for estimating the copy's norm/loss. A practical local-energy observable can have much worse fluctuations than a bounded test function; ESS alone is not its error bar. The observed $\widehat\rho=119.46$ is a sample diagnostic, not a certified population value.

**Numerical linear algebra: projected eigenproblems and inexact iteration.** In a fixed linear state space $V$, exact copying of $(I+\alpha(H-E))\psi$, followed by normalisation, is an iteration involving $P_VHP_V$. A stationary state satisfies the Rayleigh–Ritz/Galerkin equation

$$
P_V(H-E_{\rm var})\psi=0.
\tag{14}
$$

It can have a large nonzero residual outside $V$. In a smooth normalised nonlinear class, a differentiable exact amplitude projection with free scale has the analogous fixed-point condition

$$
\langle\partial_i\psi,(H-E_{\rm var})\psi\rangle=0.
\tag{15}
$$

To see this without an algorithmic assumption, minimise distance from the target over both scale and parameters. At a fixed projective state, the optimal scale absorbs $1+\alpha(E_{\rm var}-E)$; differentiating in directions orthogonal to $\psi$ gives (15). A nonvariational shift $E$ therefore does not invalidate this condition when scale is free. It is a necessary stationarity result, **not** a theorem of attraction, global convergence or small fixed-node error.

For a fixed sequence of linear operators, copies introduce local errors $e_j$ with the exact variation-of-constants identity

$$
\widetilde\psi_k-\psi_k
=\sum_{j=0}^{k-1}A_{k-1}\cdots A_{j+1}e_j
\tag{16}
$$

(plus propagated initial error, if present). The nonlinear counterpart uses the derivative of the normalised update, including reoptimisation. Under a genuine contraction bound $\Vert F(u)-F(v)\Vert \le\gamma\Vert u-v\Vert $, $\gamma<1$, and local errors at most $\varepsilon$, the standard perturbed-contraction/discrete-Gronwall result is

$$
\|\widetilde\psi_k-\psi_*\|
\le\gamma^k\|\widetilde\psi_0-\psi_*\|
 +\varepsilon\frac{1-\gamma^k}{1-\gamma}.
\tag{17}
$$

This is proved by iterating the scalar inequality; no quantum-state assumption enters. It gives an error floor if injection stays finite, and permits convergence if injection vanishes sufficiently fast. Inexact Krylov analysis likewise controls accumulated operator errors rather than calling every local truncation fatal; see [Simoncini–Szyld (2003)](https://epubs.siam.org/doi/10.1137/S1064827502406415). Neither the required contraction nor the relevant error bound has been established for the current adaptive loop.

These results solve well-defined approximation and stability problems under explicit assumptions. None proves that the particular neural or pair-product family has a small approximation error at large $N$. Conversely, the exponential Hilbert-space dimension, the number of terms in an uncompressed expansion, and the cost of evaluating its literal formula do not prove that its physically relevant states lack a compact approximation.

**Q3. Strongest arguments against and for accumulation at fixed cost**

**Against: a constrained stationary point with a nonzero normal residual, made worse by persistent or amplified fitting error.** Let $\mathcal M_C$ denote the states available at the fixed evaluation cost. A perfect amplitude-copy fixed point obeys (15), not necessarily the eigenvalue equation. At a stable projection fixed point, the remaining correction is normal to the class and the loop stalls even with infinite samples and exact optimisation. A nonzero approximation/statistical error floor can also consume shrinking round gains; spectral amplification in (5) or (16) can make it worse. F1 is compatible with this situation, and F3 demonstrates a way finite samples can create errors that are large outside the training set.

The strict variational bound is only

$$
E_{\rm var}[\psi_k]\ge E_C^{\rm var}
 :=\inf_{\psi\in\mathcal M_C}E_{\rm var}[\psi].
\tag{18}
$$

It says neither how far away this floor is nor how many improving rounds are possible. For the actual objective the corresponding bound is $E_C^{\rm FN}=\inf_{\psi\in\mathcal M_C}E_{\rm FN}[\psi]$, a different quantity. One must not use a class's variational minimum as a lower bound on its fixed-node energies.

The strongest missing premise for a large-size no-go is a lower bound on the useful correction that **every** affordable copy loses, along the relevant trajectory, or an independently established harmful error floor. Neither F1's fitted residual nor F3's failed member supplies that premise. Fixed dimension alone cannot forbid many improving parameter updates.

**For: projection can preserve a descent direction repeatedly without reproducing the exact Krylov vector.** Let $g=(H-E_{\rm var})\psi$, $\Vert \psi\Vert =1$, and let $P_T$ project onto the class's normalised tangent space. In the small-step, exact-population-projection limit, $\alpha=-\tau<0$,

$$
\psi_{\rm new}=\psi-\tau P_Tg+O(\tau^2),\qquad
E_{\rm var}[\psi_{\rm new}]-E_{\rm var}[\psi]
=-2\tau\|P_Tg\|^2+O(\tau^2).
\tag{19}
$$

The same fixed set of parameters can thus accumulate gains while its tangent space changes. A conditional quantitative statement is: if, on the relevant region,

$$
\|P_Tg\|^2\ge\mu(E_{\rm var}-E_*),\quad\mu>0,
\tag{20}
$$

then the associated continuous projected descent has $E(t)-E_*\le e^{-2\mu t}[E(0)-E_*]$. This follows by integrating (19)'s differential limit. It does not assert that (20) holds here, or that the finite energy-optimal steps are small. It demonstrates why fixed cost does not itself imply saturation after one or two rounds.

F2 is the strongest direct positive evidence: three actual rounds at fixed $T$, a full-space fixed-node grade, and class members substantially better still. F3 is not a counterexample to that capacity: its larger class contains the successful smaller state. F4 makes the positive claim narrower: an uncompressed greedy loop is a restricted Krylov choice and has no demonstrated advantage over Lanczos at the same order. Successful copying would earn its relevance by accumulation at controlled evaluation cost. It need not track the uncompressed greedy path; F2's copies already drift from it while preserving energy.

**One measurable separator for the stated fixed-node objective.** For each actual stored input $\psi_k$, grade its exact next target $t_k$ and the fitted copy $\chi_k$, and define

$$
\boxed{\displaystyle
\eta_k(C,N)=
\frac{E_{\rm FN}[\chi_k]-E_{\rm FN}[t_k]}
     {E_{\rm FN}[\psi_k]-E_{\rm FN}[t_k]}}
\qquad\text{when }G_k^{\rm FN}:=E_{\rm FN}[\psi_k]-E_{\rm FN}[t_k]>0.
\tag{21}
$$

This is the **energy penalty of copying divided by that same round's useful gain**. Exactly,

$$
E_{\rm FN}[\psi_k]-E_{\rm FN}[\chi_k]
=(1-\eta_k)G_k^{\rm FN}.
\tag{22}
$$

If $\eta_k$ stays bounded below 1 by a positive margin over the useful rounds, copying preserves a finite share of their gains. If $\eta_k\to1$, those gains are erased; if it exceeds 1, the copy reverses that round. The penalty can be negative: a copy can improve upon its target. At $G_k^{\rm FN}\le0$, the exact step itself supplies no positive gain to retain and the ratio is not the appropriate criterion.

This one scalar is the correct separator for the actual procedure; its **behaviour with round and size**, not one early value, is needed. A positive measured value cannot certify an intrinsic class limit: that would require controlling the best attainable copy. The familiar correction residual is a useful diagnostic but cannot replace (21): equations (5), (7), and F2's 0.594 versus 0.850 show why its magnitude alone is insufficient. Nor does an error's spectral amplification factor alone determine its fixed-node penalty.

If exact gains contract the remaining fixed-node error to a common limit by a factor $0<\kappa<1$, and $\eta_k\le\eta<1$, then (22) conditionally gives a contraction factor at most $1-(1-\eta)(1-\kappa)$. An absolute copying penalty $b>0$ instead gives the scalar floor $b/(1-\kappa)$. These statements require the same limiting map; copying can change the trajectory, so this is a model to verify, not an inferred law.

**Verdict:** no available evidence determines the long-round behaviour of (21) at 8×8 or larger. F1's second-round fixed-node value is missing; F3 is not a loop round; F2 is three rounds in a different class at 6×6. The facts support failure of the tested procedures and genuine success in the smaller system. They do not decide whether a fixed-cost class at 8×8 can sustain many gains.

**Comparison with the lead, after reading items 52–56**

* **52a: agree with the stationarity condition; narrow the conclusion.** Exact population amplitude projection with free scale gives (15). It does not prove convergence to the global class optimum or attraction for every negative step size. Equation (18) is a variational bound, not a fixed-node bound. The lead has correctly withdrawn the interpretation that F2's falling retained share proves approach to the class floor.
* **52b–54: agree with withdrawing the transferred determinant-count scaling.** The Hubbard determinant data are not an approximation theorem for projected pair products in this spin model. A successful fit gives an upper bound on a class minimum. Ratios of such upper bounds do not bound ratios of the true minima; e.g. two achieved energies alone cannot establish $E^*_5/E^*_3\le0.20$. The later withdrawal of a $T^{-3}$ law is justified.
* **55a and its results: agree on the measured small-$K$ location; disagree with calling the population ratio loss singular.** Equation (6) is regular on full support; equation (7) names the estimator term that is ill-conditioned. The old log-amplitude problem is related, not identical. “Five rows explain the whole discrepancy” is too strong: they account for about 61% of the squared residual, and omitting them leaves 2.53% infidelity. “The same five existed in training and were fitted away” is a plausible story, not established by the reported moments.
* **F1's accompanying reach interpretation: disagree with the claimed impossibility.** The raw brief includes spins in the inputs. A two-hop evaluation dependency is a computational explanation of why the target is harder, not proof of inaccessible information or a lower bound on this class's error. The large training residual and regularisation plateau motivate the hypothesis, but do not establish it. Equations (3)–(5) specify the quantities needed to distinguish approximation, fitting and inherited-error effects.
* **55b–56: agree that symmetry and fixed-node grading are separate.** A fully symmetric class cannot reproduce the nonsymmetric component of $K$; $\mathcal I\ge1-\Vert PK\Vert ^2/\Vert K\Vert ^2\simeq0.00212$. This floor does not explain $T=3$'s 0.06184. The ten Haaf construction guarantees $E_0\le E_{\rm FN}[\psi]\le E_{\rm var}[\psi]$, but does not order fixed-node energies of different guides by their variational energies. The relevant exact statement is [ten Haaf et al., Sec. III](https://arxiv.org/pdf/cond-mat/9412037). Item 56a recognises this; its extrapolated gain ratios remain hypotheses.

The older storage account considers several different targets, including an exact frozen fixed-node eigenstate. Such a target can inherit a guide's small-amplitude boundary under additional conditions. The present target is $A\psi$, which can populate that boundary by (8). Conclusions about a bounded frozen-FN ratio therefore cannot be transferred to this loop without checking the target definition.

**Small exact checks and evidence limits**

[check_mechanism.py](check_mechanism.py) reuses the supplied `review_items46_47_scripts/common.py`. It ran locally with one CPU thread in under a second, in the 12,870-dimensional $S^z=0$ sector of the periodic 4×4 model. It reproduces $E_0=-8.457923351394852$, with two eigenpair residuals below $5\times10^{-13}$. No network training, cluster submission or new Monte Carlo samples were used.

1. **Noiseless restriction control.** Start from a full-support Marshall-sign state with structured positive amplitudes. Restrict copies to $V=\mathrm{span}\{b,Hb\}$. Round 1 copies to $4.0\times10^{-15}$ residual. Round 2's exact energy changes from −7.78651037 to −8.07386795; its exact least-squares copy stays at −7.78651037, retaining zero gain. Its residual is wholly orthogonal to $V$. Allowing the additional $H^2b$ direction removes the failure to $1.6\times10^{-15}$. This demonstrates mechanism A without finite-sample error; it does not emulate the actual network's complexity.
2. **Rare-row control.** On the same finite lattice, reduce one reference amplitude and add a finite copy amplitude at that row. The population ratio variance is 0.0025, exactly equal to the amplitude residual norm squared, but 180,032 independent Born draws miss that row with probability 0.9999999955 and would report zero ratio variance. The target itself is already in the class. Setting the reference amplitude exactly to zero also confirms that one Hamiltonian step can populate it. This demonstrates mechanism B and the support distinction, not a fitted tail exponent for 8×8.
3. **Propagation identity.** Equation (5) agrees with direct application to two different residual directions. Both happen to be damped in this toy; random multiplicative error is not automatically amplified at every size and step. No claim about the spectrum of the production copies follows from this control.

The decisive production sources were the raw `fit_result.json`, `prep_gate.json` and fit brief under `/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/round2`; `fixed5.json`, `grow.json`, `control.json`, `control2.json`, `known.json` under `ppsum_6x6`; and `fit_T1.json`, `fit_T3.json`, `check2.json` under `ppsum_8x8_fitK`. Ratio reconstruction used `/scratch/a/A.Otaifi/ppsum_8x8_fitK_data/check/termvals.npz` and `/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/sign_r2/inputs/eval_K.npz`. The stored term arrays are amplitudes, not ratios; the script divides by the signed reference before computing diagnostics.

Quoted production Monte Carlo gains remain supplied/recorded results; I did not recertify their equilibration or error bars. The new tail percentages are deterministic summaries of existing held-out rows, not independent population estimates. The remaining substantive gaps are the actual class approximation floor, the distribution and propagated spectrum of F1's residual, and long-round fixed-node gain retention at 8×8+. None is settled by the toy or by the supplied records.
