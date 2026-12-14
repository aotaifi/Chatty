**Result.** None of the one-exchange replacements is a reliable stand-in across these classes: a good initial cosine does not ensure the right fixed point. Five Jacobi sweeps recover about 95–96% of the available FN improvement in all four classes, but use multiple exchanges. Undamped Jacobi retains a period-two error even at many sweeps. Exact ρ reproduces HF and reaches 100% recovery; constant ρ gives zero.

**Provenance for every number:** structural counts and identities are exact; all floating table entries are **ES/SL**: deterministic full-configuration sums, limited by eigensolver/optimizer/integration tolerances (no sampling or statistical errors). Evar at a specified θ is an exact sum; its optimized θ is solver-limited. J1=1, J2=0.5, 4×4 periodic, N=16, all 12870 Sz=0 states; energies below are per site. Source: `followup_final.json`, with full precision and θ vectors; large traces live under the requested scratch directory.

| Class | Evar(θ*)/N | EFN(θ*)/N | Evar(θFN)/N | EFN(θFN)/N | Recoverable FN gap/N |
|---|---:|---:|---:|---:|---:|
| A | -0.464223318 | -0.491648455 | -0.305534171 | -0.504488265 | 0.012839809 |
| B | -0.486646611 | -0.501827779 | -0.355961364 | -0.505429805 | 0.003602026 |
| C | -0.505296789 | -0.508596468 | -0.337845061 | -0.511504553 | 0.002908085 |
| D | -0.505667417 | -0.509610432 | -0.277980037 | -0.513093336 | 0.003482904 |

**Damped descent endpoints, ES/SL.** Each cell is `status: Evar/N, EFN/N; recovered %`, with recovery 100[EFN(θ*)−EFN(end)]/[EFN(θ*)−EFN(θFN)]. F=regular force zero to tolerance; I=constant identity; R=metric collapse/runaway; S=numerical step/eigensolver stall; N=guide-node approach; P=denominator-pole approach; M=iteration limit, not a fixed point. Non-F/I cells report the last valid iterate, not an extrapolated endpoint.

| Estimate | A | B | C | D |
|---|---|---|---|---|
| L | R: -0.250028, -0.467500; -188.1 | F: -0.259879, -0.471847; -832.3 | F: -0.497197, -0.508383; -7.4 | F: -0.493534, -0.511261; 47.4 |
| Jλ,0.5 | R: -0.250029, -0.467546; -187.7 | S: -0.250689, -0.447865; -1498.1 | F: -0.489820, -0.509123; 18.1 | M: -0.450252, -0.509950; 9.8 |
| Jλ,1 = m=1 | R: -0.250027, -0.467258; -190.0 | S: -0.251158, -0.448061; -1492.7 | F: -0.492884, -0.509260; 22.8 | N: -0.496184, -0.512732; 89.6 |
| Jλ,1.3 | R: -0.250026, -0.467176; -190.6 | S: -0.251223, -0.448199; -1488.9 | F: -0.494681, -0.509239; 22.1 | N: -0.494802, -0.512631; 86.7 |
| Jλ,2 | R: -0.250028, -0.467456; -188.4 | S: -0.250920, -0.447936; -1496.2 | F: -0.496917, -0.508825; 7.8 | F: -0.496394, -0.511285; 48.1 |
| JE,0.5 | R: -0.250023, -0.466665; -194.6 | S: -0.251700, -0.448051; -1493.0 | S: -0.258247, -0.470333; -1315.8 | N: -0.456819, -0.507463; -61.7 |
| JE,1 | R: -0.250029, -0.467543; -187.7 | S: -0.251737, -0.448095; -1491.7 | P: -0.250000, -0.466657; -1442.2 | N: -0.495256, -0.512719; 89.3 |
| JE,1.3 | R: -0.250027, -0.467290; -189.7 | S: -0.251754, -0.448218; -1488.3 | P: -0.250000, -0.466694; -1440.9 | N: -0.492996, -0.512695; 88.6 |
| JE,2 | R: -0.250029, -0.467513; -188.0 | S: -0.251639, -0.448416; -1482.8 | F: -0.495868, -0.508996; 13.7 | N: -0.488358, -0.511683; 59.5 |
| LJλ,1 | R: -0.250029, -0.467514; -188.0 | S: -0.251255, -0.448321; -1485.5 | F: -0.497264, -0.507955; -22.1 | F: -0.496805, -0.511224; 46.3 |
| LJλ,1.3 | R: -0.250027, -0.467261; -189.9 | S: -0.250111, -0.447449; -1509.7 | F: -0.497257, -0.507946; -22.4 | F: -0.496829, -0.511248; 47.0 |
| m=2 | F: -0.314925, -0.504420; 99.5 | F: -0.345189, -0.505292; 96.2 | F: -0.493431, -0.510392; 61.7 | N: -0.494227, -0.512720; 89.3 |
| m=3 | F: -0.256892, -0.496805; 40.2 | F: -0.322000, -0.503666; 51.0 | F: -0.493061, -0.510880; 78.5 | N: -0.494076, -0.512605; 86.0 |
| m=5 | F: -0.283312, -0.503848; 95.0 | F: -0.350341, -0.505286; 96.0 | F: -0.494048, -0.511401; 96.4 | F: -0.493914, -0.512950; 95.9 |
| exact | F: -0.305534, -0.504488; 100.0 | F: -0.355962, -0.505430; 100.0 | F: -0.495092, -0.511505; 100.0 | F: -0.494302, -0.513093; 100.0 |
| constant | I: -0.464223, -0.491648; -0.0 | I: -0.486647, -0.501828; -0.0 | I: -0.505297, -0.508596; 0.0 | I: -0.505667, -0.509610; 0.0 |

Runaway is substantial: A/B one-exchange paths typically degrade Evar toward −4 total (−0.25/site), often worsening EFN too; B Lanczos instead reaches a bad regular fixed point. C JE,1 and JE,1.3 approach a denominator pole and must not be interpreted as genuine force zeros. D includes node-limited trajectories; these are failures even when their last EFN is improved. Smaller damping is separately recorded in `followup_damping.json`; stopping coordinates near singularities are not reproducible optima.
Halving the Euler error tolerance changes the m=5 endpoint EFN/N by at most 7.7e-07 (ES/SL); all four remain regular fixed points. This verifies the reported 95–96% recovery against damping. It does not establish a general descent theorem.
D Jλ,0.5 remains unresolved after 13600 steps: α=1.097177, natural force norm 1.47e-05 (ES/SL), with continued drift. No finite fixed point is established; a diagnostic local root solve also failed. The sign-changing run is exploratory, and this limit is not hidden as convergence.

**Direction diagnostics, ES/SL.** Entries are cos/r, with cos=(g̃ᵀS⁺g)/√[(g̃ᵀS⁺g̃)(gᵀS⁺g)] and r=√[(g̃ᵀS⁺g̃)/(gᵀS⁺g)]; positive cosine means −S⁺g̃ is initially downhill in EFN. A reports signed g̃/g (all three true gradients are positive). `*`=θ*, `h`=(θ*+θFN)/2, `u`=θ*+linspace(0.025,−0.02,d), with D’s α increment set to 0.025. `s` is an additional D guide with amplitude parameters fixed at θ* and α=0.9. A zero estimate has undefined cosine, denoted —.

| Estimate | A* | Ah | Au | B* | Bh | Bu |
|---|---:|---:|---:|---:|---:|---:|
| L | +0.888 | +0.609 | +1.062 | -0.076/0.823 | -0.697/0.571 | 0.882/0.954 |
| Jλ,0.5 | +0.262 | +0.448 | +0.259 | 0.998/0.258 | 0.981/0.845 | 0.950/0.239 |
| Jλ,1 = m=1 | +0.486 | +0.864 | +0.486 | 0.977/0.413 | 0.989/1.190 | 0.958/0.447 |
| Jλ,1.3 | +0.606 | +0.991 | +0.610 | 0.941/0.469 | 0.996/1.114 | 0.961/0.555 |
| Jλ,2 | +0.861 | +1.067 | +0.869 | 0.700/0.558 | 0.579/0.362 | 0.964/0.755 |
| JE,0.5 | +0.277 | +0.464 | +0.275 | 0.999/0.308 | 0.976/1.167 | 0.998/0.288 |
| JE,1 | +0.512 | +0.946 | +0.512 | 0.997/0.501 | 0.980/1.904 | 0.999/0.540 |
| JE,1.3 | +0.639 | +1.153 | +0.639 | 0.987/0.573 | 0.984/2.093 | 1.000/0.672 |
| JE,2 | +0.907 | +1.391 | +0.899 | 0.896/0.650 | 0.994/1.873 | 1.000/0.906 |
| LJλ,1 | +1.213 | +0.864 | +1.333 | -0.253/1.040 | 0.949/0.440 | 0.899/1.027 |
| LJλ,1.3 | +1.304 | +0.991 | +1.403 | -0.252/1.034 | 0.998/0.740 | 0.900/1.022 |
| m=2 | +0.700 | +0.614 | +0.720 | 0.984/0.605 | 0.966/0.443 | 0.981/0.688 |
| m=3 | +0.827 | +0.920 | +0.842 | 0.995/0.766 | 0.999/1.018 | 0.991/0.821 |
| m=5 | +0.939 | +0.986 | +0.947 | 0.999/0.916 | 0.999/1.071 | 0.998/0.939 |
| exact | +1.000 | +1.000 | +1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 |
| constant | 0 | 0 | 0 | —/0.000 | —/0.000 | —/0.000 |

| Estimate | C* | Ch | Cu | D* | Dh | Du | Ds |
|---|---:|---:|---:|---:|---:|---:|---:|
| L | 0.827/13.555 | 0.849/20.675 | 0.502/13.639 | 0.763/8.384 | 0.582/11.082 | 0.570/6.761 | 0.785/7.759 |
| Jλ,0.5 | 0.690/0.246 | 0.978/1.189 | 0.523/0.370 | 0.817/0.320 | 0.799/1.164 | 0.751/0.370 | 0.877/0.255 |
| Jλ,1 = m=1 | 0.996/0.751 | 0.937/4.494 | 0.914/0.587 | 0.997/0.790 | 0.669/5.838 | 0.969/0.661 | 0.921/0.902 |
| Jλ,1.3 | 0.985/1.327 | 0.921/7.750 | 0.993/0.822 | 0.977/1.276 | 0.633/10.490 | 0.992/0.916 | 0.933/1.528 |
| Jλ,2 | 0.937/3.578 | 0.902/19.737 | 0.862/1.979 | 0.895/3.166 | 0.596/25.874 | 0.866/1.981 | 0.960/3.794 |
| JE,0.5 | 0.566/0.246 | 0.857/0.662 | 0.380/0.422 | 0.743/0.322 | 0.818/0.560 | 0.658/0.397 | 0.760/0.190 |
| JE,1 | 0.990/0.688 | 0.981/2.452 | 0.770/0.603 | 0.991/0.743 | 0.824/2.062 | 0.915/0.658 | 0.929/0.700 |
| JE,1.3 | 0.991/1.223 | 0.962/4.379 | 0.954/0.750 | 0.987/1.189 | 0.750/3.730 | 0.989/0.861 | 0.949/1.225 |
| JE,2 | 0.942/3.355 | 0.926/11.707 | 0.918/1.651 | 0.905/2.966 | 0.648/9.759 | 0.908/1.762 | 0.974/3.175 |
| LJλ,1 | 0.860/14.082 | 0.915/8.190 | 0.556/17.177 | 0.804/8.083 | 0.669/5.838 | 0.612/8.092 | 0.868/3.635 |
| LJλ,1.3 | 0.866/13.423 | 0.921/7.750 | 0.563/17.460 | 0.814/7.467 | 0.633/10.490 | 0.619/8.031 | 0.911/2.631 |
| m=2 | 0.997/0.831 | 0.935/2.441 | 0.966/0.771 | 0.997/0.863 | 0.797/2.321 | 0.982/0.819 | 0.998/0.843 |
| m=3 | 0.999/0.909 | 0.956/2.409 | 0.987/0.866 | 0.999/0.934 | 0.786/2.823 | 0.993/0.899 | 0.999/0.942 |
| m=5 | 1.000/0.964 | 0.980/1.624 | 0.998/0.952 | 1.000/0.974 | 0.889/1.765 | 0.999/0.964 | 1.000/0.986 |
| exact | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 |
| constant | —/0.000 | —/0.000 | —/0.000 | —/0.000 | —/0.000 | —/0.000 | —/0.000 |

**Classes and minima.** A/B are unchanged: Marshall sign times exp(θNN FNN [+ θNNN FNNN]), with σ=±1. C=Marshall sign times exp(Σd θd Fd), where Fd sums each unordered pair at displacement ±d once and d={(0,1),(0,2),(1,0),(1,1),(1,2),(1,3),(2,0),(2,1)}. The omitted (2,2) removes the fixed-Sz constant. These eight parameters enforce translations but not rotations; the selected variational minimum is anisotropic. C cannot contain the ground state because of its fixed sign. D=C×[cos α+sin α P], P=Σelementary plaquettes σiσjσkσl/16, has nine parameters and movable signs. Eight variational starts, including signed chambers, find the same D minimum up to overall sign. D’s minimum has Marshall signs; the α=0.9 diagnostic has 72 reversed configuration signs.
The minima are numerical, not global certificates; D’s θFN is a minimum within the starting sign chamber. In the Marshall sign chamber C/D have an exact FN-flat direction: add the same shift to all odd-parity-displacement coefficients; Σodd Fd is unchanged on SF exchanges. Consequently θFN and its Evar are not unique; the exact-gradient flow can reach the same minimum EFN with a different Evar. The reference representative above is kept fixed for the halfway diagnostics.

**Estimator and flow.** All estimates use normalized (ψρ)² to weight the same local SF derivative, with no derivative through ρ, τ or E′. λ=EFN; Jλ and JE use E′=λ and E′=E. L optimizes τ≥0 in span{ψ,−(H−E)ψ}; LJλ optimizes the full filtered target at each c, exactly the previous “opt” rule, including τ=0 and ∞. Given these global scalars, the ratios use one-exchange guide values; λ is an oracle here, not a free walker-free observable. Frozen Jacobi starts at ρ0=1 and applies ρm+1=B(aρm)/[a(K+EL−λ)], with harmless global rescaling; m=1 equals Jλ,1. Only m>1 uses further exchange shells.
The actual update is θ←θ−ηS⁺g̃, S=Covψ²(O,O). Adaptive explicit Euler compares the next vector field with the current one (relative tolerance 0.12, metric step ≤0.06, η≤4); no true-EFN acceptance filter or root-solver replacement is used. A regular fixed point requires both natural norm <2×10⁻⁷ and component norm <2×10⁻⁶; metric eigenvalue <10⁻⁶, a denominator <10⁻⁵, or loss of step/eigen precision stops separately. Full traces retain iterations, forces, τ, denominators, signs and eigen residuals; `continued_from` preserves each continuation.

**Controls:** `followup_verification.json` passes. Independent unordered-SF-bond sums agree within 1.5e-13; exact ρ agrees with HF within 2.7e-14; constant ρ gives ≤3.9e-15 despite nonzero true gradients (the deliberately broken replacement fails). Independent full-space five-point derivatives agree within 4.9e-08. The 441-dimensional translation/spin-inversion eigensolve agrees with unrestricted full-space energies within 3.3e-12; residuals are always evaluated in all 12870 states. These are ES floating-point/SL residuals, not error bars.
All recorded diagnostic denominators are positive, including D’s signed point. The C JE,1 and JE,1.3 terminal minima are 3.78×10⁻⁷ and 1.47×10⁻⁶; moving respectively 10⁻⁵ and 10⁻⁴ farther in the normalized update direction gives negative denominators at two configurations (exact-sum check: `followup_boundaries.json`). Their limiting estimator is undefined, so the apparent force zeros are P, not F. Node approaches invalidate a smooth continuation in D; no global differentiability is assumed.
Undamped-sweep convergence has a structural obstruction: at θ*, every kept NN exchange flips the parity of NA↑. Thus T=(D−λ)⁻¹B, D=diag(HFN), has eigenvectors φ and (−1)^NA↑φ with eigenvalues +1 and −1. At θ*, the relative S⁺ gradient errors after 300 sweeps are A: 5.99e-05, B: 0.00593, C: 0.000955, D: 0.00216 (ES/SL), with persistent even/odd partners at 301. More sweeps alone do not eliminate this; lazy Jacobi, e.g. (I+T)/2, would remove this particular period-two mode.

**Assessment and next check.** Pure Jλ,1 is a useful local proposal in C/D, but its wrong fixed points, A/B runaway and D node failures prevent treating it as the true gradient. The relevant error is in SF-edge differences of ρ²; a small bias can dominate when the true gradient approaches zero. Lanczos and LJ can even point uphill at θ*; changing c or substituting E for λ does not cure this. Five sweeps give the strongest tested approximation across these classes, not a universal substitute, and are no longer one-exchange. Before trusting 8×8, on an available 6×6 exact reference I would compare natural-gradient angles and norms along entire descents, especially near the true stationary set and nodes; require regular endpoint FN-gap recovery under smaller damping; test lazy versus undamped Jacobi and its slow modes; and separately test replacing oracle λ plus sampling variance of squared weights. A full Sz=0 6×6 table has 9,075,135,300 states, so any symmetry reduction or truncation must be stated rather than calling a sampled subset exact.

**Reproduce:** `python3 followup_check.py --references followup_results.json --output followup_full.json`; `python3 followup_check.py --phase points --output followup_points.json`; `python3 verify_followup.py --input followup_points.json`; repeat the selected descents with `--flow-tol .06`, and continue capped trajectories with `--resume --continue-unfinished --max-steps 10000` in a separate output/cache; then `python3 write_followup.py`. Exact commands and input hashes are in `followup_manifest.json`; tables are `followup_directions.tsv` and `followup_endpoints.tsv`. CPU only; no cluster jobs; original `ANSWER.md` and `exact_check.py` unchanged.
