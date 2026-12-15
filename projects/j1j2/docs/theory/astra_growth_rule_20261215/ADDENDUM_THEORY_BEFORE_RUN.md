# Revised predictions before the addendum calculations

The verified full 4x4 pair product has zero unresolved residual and zero FN
gradient. The addendum explicitly permits a restricted 4x4 form. Use that
fallback for repeated nonlinear optimizations; label it everywhere. Do not
present it as a new measurement of the unrestricted 8x8 state. A 4x6 exact-sum
point is optional and is separate from this controlled restriction.

**Exact FN growth statistic.** With normalized psi and old tangent J, let
`Q=projector(span{psi,J})`, `W=(1-Q)Z`, and `gF=gamma/psi`. Then
`sF=||P_W gF||^2/||gF||^2`. Also report its conditional share relative to
`||(1-Q)gF||^2`, and the corresponding two variational-residual shares.
In Born-score coordinates the target is `qF=gamma/psi^2`, not the local
energy. The same Gram/correlation solve as for the residual applies. Thus
the 8x8 null residual correlations do not imply null FN correlations.
They also do not imply large FN correlations: that requires the actual FN
slope. A single residual is always one vector; call it lower dimensional
only relative to specified feature subspaces or a sequence of gradients.

**Exact natural direction.** `S=J^T J`, `g=J^T gF`,
`d=-S^+ g/sqrt(g^T S^+ g)` gives `||Jd||=1`. For this frozen direction,
`Ad(x)=sum_bad Hxy psi_y/psi_x [Od(y)-Od(x)]` and the mixed estimator is
`2<Ad>_m`. Its independent-sample signal-to-noise is `|<Ad>_m|/sd_m(Ad)`.
Factor 2 cancels from the ratio. Autocorrelation, common ancestry and the
cost of evaluating Od on neighbours must be added to convert this into cost.

**Exact identity strengthening B1:** `<Ad>_(psi^2)=0` for every direction,
because each symmetric bad edge cancels its reverse. Therefore the usual
extrapolated pure estimator reduces exactly to `2<Ad>_m`. It is still biased:
with normalized positive guide a and FN state phi, Z=<a,phi>,
`<Ad>_(phi^2)-2<Ad>_m = <(phi-a)^2 Ad> + 2(Z-1)<Ad>_m`.
The right side is quadratic in the state error only with regular moments.
Cosine alone can hide a factor-of-two error in the uncorrected mixed force.

**Conditional near a fixed point:** write `phi/a=1+chi`,
`sigma_chi ~ sigma_EL/Delta_eff` and
`SNR_sample ~ |rho(Ad,chi)| sigma_EL/Delta_eff`.
The spectral gap gives `Delta_eff>=Delta` at leading order; hence an upper
bound, not a prediction or a lower bound. Equal local-energy variance and
equal mean sign-violating bond weight do not determine rho, the relevant
gap, or the force variance. They cannot determine an 8x8 sample budget.
For `Bx=sum_bad wxy`, `wxy=Hxy psi_y/psi_x>=0`, Cauchy gives
`Ad(x)^2 <= Bx sum_bad wxy [Od(y)-Od(x)]^2`.
This supplies a grade-measurable second-moment bound if directional neighbour
scores are accumulated; Bx alone is insufficient.

**Prediction to test:** along the same smooth direction toward an FN fixed
point, the mixed signal vanishes linearly with guide error, whereas the raw
diagonal Ad variance can approach a nonzero constant. Required independent
samples then grow as inverse squared distance. No universal power of lattice
size follows without locality, correlation-length and direction assumptions.

Concentration will be reported in the lowest-amplitude tenth of the Born
measure, matching the addendum's sampled-row definition. On an orbit basis,
sort physical configuration probabilities `psi_orbit^2/orbit_size`, accumulate
Born weight `psi_orbit^2`, and sum the residual/gradient norm in that bin.
Fractionally include the boundary orbit. Do not confuse this with the lowest
tenth of configurations under the counting measure.

Nonlinear finite gains need independent refitting and rebuilding H_FN; a
first-order score does not rank them by theorem. In-form FN descent must
report both energies and the recovered fraction of initial FN error. An
endpoint close to a guide zero is an attained improvement, not a certified
smooth minimum. Every numerical extrapolation to 8x8 is a conjecture with
a stated probability and refutation condition in ANSWER.md.

## Algebraic sharpening: specified Hessian directions, not random score products

For `v=e_i-e_j`, the site transposition is `Q=I-vv^T`. Therefore
`Delta f=Q f Q^T-f=v w^T+w v^T`,
`w=-fv+(v^T f v)v/2`, which has rank at most two. Every configuration's
up/down submatrix change also has rank at most two. Consequently
`D(f+Delta f)=D(f)+D'(f)[Delta f]+D''(f)[Delta f,Delta f]/2`
is exact, with no Taylor remainder. Away from singular M,
`D''/D=(tr G Delta M)^2-tr(G Delta M G Delta M)`.
Projection is linear and preserves this polynomial identity.

For the unrestricted symmetric pair matrix, the state and every first
derivative lie in the removed span. Thus, writing n for the raw state's norm,
`r_perp=-(1/(4n)) sum_b J_b (1-P_{psi,J}) P_G D''[Delta f_b,Delta f_b]`.
This is an exact, Hamiltonian-selected second-derivative closure. For a
restricted pair matrix, the first-derivative remainder also remains.
This qualifies the first note's statement that tangent subtraction need not
leave only a quadratic term: it need not in the occupation-wise exchange
representation or a restricted tangent, but it does in this specific global
pair-matrix representation with every symmetric entry active.

Random products of projected scores are not these Hessian columns: the
negative trace contraction and the signed symmetry-component sum are
essential. The addendum's random-product null result does not refute this
closure. It remains an open numerical question whether a few of these exact
directions suffice on the measured 8x8 state.
