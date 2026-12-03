#!/usr/bin/env python3
"""s2_terms.py ROOT: the two 'terms to read on a miss' of the round-2 gate (STORAGE_PROBLEM.md ROUND-2 GATE FROM M1), computed from the staged run's files (after consts, targets, fit).
(1) HELD-OUT FIT ERROR of round 2 against round 1's (copy loss up): fit_result.json of the round-2 fit (net_2 on c_2 = r_1 + ln|u_2|) vs stage 1's fit_lin_s1/fit_result.json, both W-weighted rms on the same held-out rows with the same stage-1 weights, plus the error relative to the step's own size.
(2) POOL ESTIMATE OF THE EXACT ROUND-2 GAIN (gain down): the exact round-2 step ln|u_2| on the pool vs round 1's ln|u_1| (same stage-1 W): G_2 ~ G_1 x <(ln|u_2|)^2>_W / <(ln|u_1|)^2>_W, G_1 = E(P0) - E(E1) = 9.524e-5 +- 1.5e-5 (r8x8_stage1 ANALYSIS_S1.md) [conj: the FN gain of a log step is quadratic in its size];
    and the p = 1 Ritz (VMC) gain per site from the constants, round 2 (psi_1's mu2, mu3, alpha_2) vs round 1 (M1 vmc_pooled.json: E1 - E): ratio R.  The expected stored gain = G_2 - copy loss (copy loss ~ fit error^2 term: G_2 x (rms_fit_ho / rms_step)^2, same conj)."""
import sys, json, numpy as np
ROOT = sys.argv[1]; S1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1'; G1 = 9.524e-5
r2 = json.load(open(f'{ROOT}/fit/out/fit_result.json')); r1 = json.load(open(f'{S1}/fit_lin_s1/fit_result.json'))
SUB = np.load(f'{ROOT}/inputs/sub450k.npz'); IDX = SUB['idx']; W = np.load(f'{S1}/fit_lin_s1/weights.npz'); ho = W['ho'][IDX]; Who = W['Who'][IDX] / SUB['p']; Who = Who / Who.sum(); c1_r1 = np.load(f'{S1}/targets/c1.npy')[IDX]
Z = np.load(f'{ROOT}/fit/out/c2_all.npz'); c2 = Z['c2']; r1x = Z['r1']; u2 = Z['u2']; step2 = c2 - r1x
K = json.load(open(f'{ROOT}/inputs/consts_psi1.json')); M1 = json.load(open('/scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/vmc_pooled.json'))
m_step1 = float(np.sum(Who * c1_r1 ** 2)); m_step2 = float(np.sum(Who * step2 ** 2))
print(f"(1) held-out fit error, same rows and weights: round 1 rms_w {r1['rms_w_ho']:.5f} (target rms {r1['rms_w_ho_baseline_r0']:.5f}, ratio {r1['ratio']:.3f}); round 2 rms_w {r2['rms_w_ho']:.5f} (target c_2 rms {r2['rms_w_ho_baseline_r0']:.5f}, ratio {r2['ratio']:.3f}); round-2 error / its own step ln|u_2| (rms {np.sqrt(m_step2):.5f}): {r2['rms_w_ho'] / np.sqrt(m_step2):.3f}; round-1 error / its step (rms {np.sqrt(m_step1):.5f}): {r1['rms_w_ho'] / np.sqrt(m_step1):.3f}")
print(f"    copy loss up if round 2's error is larger than round 1's (ratio {r2['rms_w_ho'] / r1['rms_w_ho']:.2f}x); ")
Gs = G1 * m_step2 / m_step1
print(f"(2) exact round-2 step on the pool: <(ln|u_2|)^2>_W {m_step2:.4e} vs round 1 <(ln|u_1|)^2>_W {m_step1:.4e} (ratio {m_step2 / m_step1:.3f}); pool estimate of the exact round-2 gain G_2 = {G1:.3e} x ratio = {Gs:.3e} per site [conj; amp lead's table 0.4-1.1e-4]")
a, m2, m3 = K['alpha'], K.get('mu2'), K.get('mu3'); dE = float('nan') if m2 is None else (2 * a * m2 + a * a * m3) / (1 + a * a * m2) / 64
dE = abs(dE); dE1 = abs(M1['E1']['value'] - M1['E']['value']) / 64
print(f"    p=1 Ritz (VMC) gain per site: round 2 {dE:.3e} (NOT AVAILABLE: no consts job ran; alpha is M1's, fixed) vs round 1 {dE1:.3e} (M1 vmc_pooled.json): ratio {dE / dE1:.3f}; G_1 x ratio = {G1 * dE / dE1:.3e}")
cl = Gs * (r2['rms_w_ho'] / np.sqrt(m_step2)) ** 2
print(f"    copy loss estimate (quadratic in the relative fit error) {cl:.3e}; stored gain estimate G_2 - copy loss = {Gs - cl:.3e} (registered: 0.1-1.0e-4, central 0.5e-4)")
print(f"    frac of pool rows with u_2 < 0: {float(np.mean(u2 < 0)):.2e}")
