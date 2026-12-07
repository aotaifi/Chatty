# Copy-loss law: adversarial review (reviewer worker, 2026-12-07)

Verdict: the law is correct algebra for the quadratic model of psi*e^g with a Born-weighted (psi^2) projection. The reading "generically L/G ~ eps^2" does not follow from it: the generic estimate is L ~ Q[e]. All results below are second order in g.

1. HOLDS WITH CORRECTION. Exact identity: E(g) = <e^{2g}E_L>/<e^{2g}> + (1/2) sum_{x!=y} (-H_xy psi_x psi_y)(e^{g_x}-e^{g_y})^2 / sum psi^2 e^{2g}.
   This gives Q[g] = K[g] + 2<(g-<g>)^2 r>, with K[g] = (1/2) sum_{x!=y} (-H_xy psi_x psi_y)(g_x-g_y)^2 / sum psi^2, and B is the polarisation of Q.
   The normalisation adds -4<g><g,r>. Writing 2<g^2 r> without centring is wrong at second order (random-H toy: relative error 4e-2 at t=1e-2 and 4e-3 at t=1e-3).
   The centred Q matches the numerical Q on 4x4 J1-J2 (3.39564e-2 against 3.39576e-2). K is a Dirichlet form only where -H_xy psi_x psi_y >= 0. On frustrated or sign-violating bonds it is not, and Q can be indefinite (random-H toy: 25 of 200 eigenvalues are negative).
2. HOLDS if Q[r] > 0: alpha = -<r,r>/Q[r] and G = <r,r>^2/Q[r] = Q[g*] = -alpha<r,r>. If Q[r] <= 0, the quadratic model has no minimum along r.
3. HOLDS: L = 2 eps^2 G - 2B(f,e) - Q[e] exactly in the model, provided <e,f> = 0 in the psi^2 metric (it uses -2<e,r> = -2<e,g*>/alpha = 2 eps^2 G).
   If f is a projection in another metric, add 2G<e,f>/<g*,g*>. This term is FIRST order in e.
   Clean form: L = Q[e] - 2 alpha <s,e>, with s = A r - lambda r, lambda = Q[r]/<r,r>, B(a,b) = <a,Ab> (checked to 5 digits).
   So the cross term vanishes for every f only when r is an eigenvector of A, i.e. g* is the full quadratic minimiser rather than a minimiser along one line. Neither the <.,.> nor the Q projection removes all cross terms. A Q projection gives beta = 0 but brings in <e,f> != 0.
   "eta^2 ~ eps^2, beta ~ 0" is NOT justified: beta = eps^2 - eta^2 + alpha<s,e>/G, so beta ~ 0 holds only if Q[e]/<e,e> ~ lambda.
   Rough e (high Rayleigh quotient): L/G ~ eta^2 >> eps^2, so eps^2 underestimates the loss. Smooth e: L/G < eps^2. If Q < 0 on e, L < 0 (the copy beats g*).
   Random-H toy, fixed eps^2 = 0.05: L/G = -0.002 (smoothest e), 0.013 (middle), 1.66 (roughest).
4. HOLDS as algebra: dL = 2<n,r> + 2B(f,n) + Q[n] (Q centred, so a non-zero <n> matters).
   For independent zero-mean noise, only E[Q[n]] survives on average. That part scales with var(n), not G.
   In a single realisation, 2<n,r> ~ |n| sqrt(<r,r>) has either sign (the toy shows -0.002 at amp 0.01), so a single extra loss is not O(var n).

Caveats at 8x8 (rms of the step ~0.035, u < 0 on a few % of rows), ranked:
 (i) Rows where u crosses zero. The numbers are inconsistent under psi^2 weights: a Born fraction p with |alpha r| > 1 forces <g^2> >= p, so p <= 1.2e-3. The "few %" must therefore be pool (tempered) rows, i.e. low-|psi|, high-|E_L| rows.
     On those rows the expansion fails. psi(1+alpha r) flips the sign there, which psi e^f cannot represent, so there is an irreducible loss outside the law. That loss could be O(1) in L/G if those rows carry the gain; this is unmeasured.
     Linear versus exponential parameterisation also changes the curvature: Q_lin[h] = Q[h] - <h^2 r>, a skewness term alpha^2 <r^3>. In the random-H toy this was -0.41 against Q[g*] = 0.78.
 (ii) Rough versus smooth error: L/G ~ eta^2, not eps^2, so the error can be a factor Q[e]<g*,g*>/(G<e,e>), either direction. Measure eta^2 and beta; do not assume them.
 (iii) Tempered fit weights: a first-order term 2G<e,f>_psi2/<g*,g*>. In the toy with |psi| weights, law 1.881 against exact 0.988.
 (iv) Fixed-node final energy: a positive factor e^g leaves the sign structure unchanged, so only the sign-violating (ten Haaf) terms and the u < 0 rows move E_FN. G and L for E_FN are a different functional, and claims 1-4 do not carry over.
 (v) Third order: ~ rms g ~ 3% generically (toy at amp 0.03: G_2nd/G_exact = 1.023), but it is dominated by the tails (toy max|g*| = 4.2).

Toy (2026-12-07_copy_loss_toy.py) ran. It tests 3 and 4 as identities against the exact E (law matches exact to <= 0.02 in L/G at rms g* <= 0.024). It catches "drop the cross term" and my broken tempered-weight fit.
It cannot test the explicit Q of claim 1 (its Q is numerical). My broken uncentred analytic Q passed every row: the centred and uncentred Q agree whenever <g> = 0, as for g* and the toy's centred n, and they differ only for f, which has <f> = 0 when the class contains a constant. To catch that bug, rerun with an uncentred n.
Its regime (psi = phi0 * small noise, Q positive, no u < 0 rows, psi^2 weights only, variational E) avoids caveats (i)-(iv), and it never varies the roughness of e at fixed eps^2.
Scripts: /scratch/a/A.Otaifi/tmp/copyloss_review/{mycheck.py,broken_tempered.py,broken_noQcentre.py}. Not checked: real 8x8 data, Monte Carlo noise in G.
