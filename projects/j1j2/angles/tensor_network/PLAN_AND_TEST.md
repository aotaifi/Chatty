KILL as a storing route (on paper, exact); what remains is growth in bond dimension, alive only if test T below passes, which I predict it will not.

## The term that kills it (notebook S3, toy-checked)
Storing psi1 = psi + beta (H - E) psi in ANY family by maximum fidelity F has   d log F / d theta = beta dE / d theta   at the
current state. At the family's energy optimum the stored state does not move at first order. A tensor network at fixed bond is
such a family, so "apply, truncate to the same bond, repeat" stalls exactly where our pair product stalls (ROADMAP 5c); an SVD
truncation (simple update) moves but stays in the family, so it cannot go below the family's optimum either.
Toy (toy_fixed_bond_storing.py/.out, J1-J2 chain 8 sites, MPS): fixed bond 2 at its optimum: move 0, energy never lower;
exact step then truncation to bond 4: keeps 0.9997 of the step's gain.
The fork (S6): Gaussian tensors give exact amplitudes at O(N^{3/2}) but are a subset of pair products (no storage); non-Gaussian
tensors hold the step, even its size-consistent product form prod_b (1 + t X_b) (bond x4 per layer of J1 gates, S4), but then
amplitudes on the torus need approximate 2D contraction, ~D^6 per configuration, and the bond must GROW every round.
So "storing is truncation with a known error" is a 1D (MPS) property; in our setting it becomes growth at generic-PEPS cost.

## What the remaining route would be, in pieces (only after T passes and the PI says "now test it")
P1 = test T below (0.5 day CPU, existing pairings). P2: write the 6x6 stored pair product as a Gaussian fPEPS of bond D_G,
projected energy within 1e-5 relative of the pair product (1-2 days, Gaussian algebra only). P3: one exact J1 gate layer at
exact 4x4 (exactly contractible), truncate to bond D in {D_G, 2D_G, 4D_G}: share of the exact step's energy gain vs D, prediction
first (3 days; needs a small fermionic PEPS code, which the project does not have: a build). P4: amplitude time and contraction
error of ratios at 8x8 torus for that D against the 1e-5 scale (1 week). Recommendation: do not start P2-P4 unless T passes.

## Test T (DESIGN ONLY): the bond our pair product needs as a fermionic tensor network
Quantity. For the stored pair product f (6x6 trained PP; 8x8 stored psi_3 pairing; paths from the FN-lead): the unprojected state
|G_cf> = exp(sum c f_ij c+_{i up} c+_{j dn})|0>, its Nambu correlation matrix on the half torus A (columns 1..L/2) in the basis
(c_{i up}, c+_{i dn}), eigenvalues nu_k in [0,1]. m_delta = number of modes kept when the discarded weight
sum min(nu, 1 - nu) <= delta. Minimise m_delta over the scale c in [1e-2, 1e2] (log grid) and diag f (the projected state is
unchanged by both, notebook S2). Bound (exact, S2): a tensor network holding the pair state needs Lambda_min = ceil(m / 2L)
virtual modes per link, D_G = 2^Lambda_min; with spin symmetry Lambda is even, so D_G is 4 or 16 at 8x8.
Prediction (written now, 2026-12-20, before any number): 8x8, delta = 1e-3: m between 36 and 56 of 64 (60%), i.e. D_G = 16 with
spin symmetry; 6x6, delta = 1e-3: m between 26 and 34 of 36. Mechanism: the pairing is nodal and long range, every transverse
momentum on the cut carries one to three entangled modes per spin.
Kill line: 8x8, m(1e-3) > 32 at the best (c, diag f) -> no spin-symmetric network of bond 4 holds our pair product; after one step
the network has bond >= 64 before truncation and >= 16 after; at ~1e9-4e12 flop per amplitude the route is dead.
Alive line: 8x8, m(1e-4) <= 32 -> D_G = 4: go to P2. In between: undecided, report the number.
Null references (same code, same output): N1, a random NON-translation-invariant Gaussian fPEPS with Lambda = 2 on the same torus
(correlation matrix by the Gaussian contraction formula, 2208.04566 Eq. 24): m must be <= 2 x 2L at every delta (exact bound),
and the whole-torus purity check (Majorana Gamma^2 = -1) must hold to 1e-12. N2, a random symmetric f of the same singular-value
spread: m near the maximum 2|A| (64 / 36), the "no area law" reference our f must sit clearly below for any route to exist.
Deliberately broken versions (must be caught in the same output): B1, the Nambu matrix with the pairing block <c_dn c_up> dropped:
purity residual O(1) on N1 and N1's count above its bound. B2, the torus counted as a cylinder (n_cross = L): N1 then reads
Lambda_min = 4 against its true 2.
