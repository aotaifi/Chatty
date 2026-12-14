# Wiki ingest: Kairon & Clark, arXiv:2609.16308 v2 (2026-12-14)

Worker for the j1j2 lead. Focus approved by the j1j2 lead (logged in wiki `log.md`).

## Commits (wiki repo /project/theorie/a/A.Otaifi/ai-workflow/second_brain)
- `edec5ef` ingest: source page, 4 figure assets, fixed_node_gfmc cross-reference, parameters +2,
  sources_to_explore +1 (+2 incremented), index, log, new `projects/j1j2/hot_cache.md` (285 words).
- Lock taken 12:27 (`wiki_write.lock`, "j1j2 ingest"), released after the commit.

## Pages
- Source: `wiki/sources/kairon2026geometric.md`
- Hot cache: `wiki/projects/j1j2/hot_cache.md` (Kairon2026, Caffarel2026, Reboredo2009 with one line each)
- Assets: `wiki/assets/kairon2026geometric/` (Figs. 2, 3a, S1, S5 as PNG)

## Routes
- All equations, theorems, lemmas, assumptions: arXiv LaTeX source v2 `main.tex` (route A).
  No journal DOI exists; arXiv DOI used.
- The paper has **no tables**. Numbers stated in the text: from `.tex`. Numbers only in
  plots (Fig. 2d weights, Fig. 3a $\rho(J)$ vs $L$, Fig. S5 amplitude errors): read from the
  tarball's vector figures rendered to PNG (route C), marked approximate on the page.
- SM equation numbers are not cited (compiled appendix numbering unchecked); SM cited by section.

## Done-test: the project's notes (docs/theory/2026-11-26_resting_energy.md l.158-159) vs the paper
1. (i) $E_{k+1}\le E_{FN,k}\le E_k$ — **agree.** Eq. 4: $\mathcal E_{k+1}\le E_k^{\rm FN}\le\mathcal E_k$,
   $\mathcal E_k=\langle\psi_k,H\psi_k\rangle$, $E^{\rm FN}_k=\lambda_0(F(\psi_k))$; also $E^{\rm FN}_{k+1}\le\mathcal E_{k+1}$ (SM Sec. I).
2. (ii) fixed points = eigenstates of $H$ or of $H_{SS}$ — **agree.** Full-support fixed point: $H\psi_\star=E_\star\psi_\star$;
   Theorem 2: if $\psi_S$ is fixed under the reduced map then $H_{SS}\psi_S=\lambda\psi_S$, $\lambda=\lambda_0(F_S(\psi_S))$;
   zero extension is an $H$ eigenstate iff $H_{RS}\psi_S=0$.
3. (iii) convergence in the ground-state chamber — **agree**, with one nuance. Theorem 1 assumes unique
   full-support $\phi_0$, $\mathrm{sgn}\psi_0=\mathrm{sgn}\phi_0$, every $F(\psi_k)$ irreducible with unique ground state,
   and $\inf_{k,x}|\psi_{k,x}|>0$. Nuance: "every wall is repulsive" is proved as (a) an inward
   energy-lowering direction at any reduced fixed point (contradiction argument, SM III.A, not a
   numbered theorem) and (b) $\kappa_\sigma>1$ only for regular one-component walls. The theorem still
   *assumes* uniform interiority; repulsion is not used to prove it.
4. (iv) support collapse in a wrong chamber — **differs.** Not proved. The paper proves excited
   fixed points have exactly $q$ unstable directions (Theorem 4) and wall reciprocity; collapse
   itself is shown numerically ($L=10$ chain: 49 of 252 pinned; $4\times2$ strip: 15 of 70) and
   asserted in the abstract ("this tension leads to the iteration driving select amplitudes to zero").
   Paper: the diagnostics "do not by themselves establish an exact reduced-support fixed point or a
   general convergence mechanism". Our note's "Proved ... (iv)" should read "shown numerically".
5. (v) $\kappa_\sigma\kappa_{-\sigma}=1$ — **agree.** SM III.B, first-order in $z$, $\kappa_\sigma=\beta_\sigma/\alpha_\sigma$; needs single
   missing component, $b_S$ simple ground state of $F_S(b_S)$, regular wall $\alpha_\sigma,\beta_\sigma>0$.
   Derivation in a subsection, not a numbered theorem.
6. "48 of 49 collapsed configurations carry the wrong sign" — **agree in substance, narrower
   scope.** Paper: "In the first-excited-state run, 48 of the 49 pinned configurations have opposite
   signs in $\phi_1$ and $\phi_0$" — one disorder realisation of the $L=10$ chain only (not "L<=14
   chains, 8-site strip"); "pinned" = $|\psi_{1000,x}|\le\epsilon$, not exactly zero. Companion: 53 of 55
   for $\phi_2$ vs a post-hoc $\chi\in\mathrm{span}\{\phi_0,\phi_1\}$.

## Worth knowing (not in our notes)
- Fig. 3a (approximate): $\rho(J)$ at $\phi_0$ ≈ 0.90 ($L=8$), ≈ 0.99 ($L=10$-14): exact map is slow even
  in the right chamber. Fig. S5: sign-flip probability $p=0.1$ leaves amplitude error ≈ 0.09-0.13.
- Paper's own proposals: drop/re-sign configurations below a tolerance; sign/amplitude bootstrap
  with Westerhout's greedy sign map. Stored/sampled version explicitly open.

## Not processed
- Proofs read, not re-derived. Figs. 1, 3b-c, S2-S4 not stored (only text numbers used).
- No concept page created; proposed: "iterative fixed-node map / sign chamber".
