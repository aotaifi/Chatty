#!/usr/bin/env python3
"""s3p_flip_overlap.py OUTDIR [--nboot 200]: overlap of the disagreement set {sgn B_0 != sgn K} (sign_BK/lnB_BK.npz, production sign rule with the stored w of B_0 and K as in s3p_sign_BK.py)
with the round-1 Lanczos flip set {u_1 < 0} (pool/rows.npz u1 = 1 + alpha_1 (E_L - E_1): the round-1 target psi_1 = v + alpha (H - E) v has sign sgn(v) sgn(u_1) on the real guide v = Re[w B_0]) on B_0's beta = 1 Born pool.
Weights: the 449920 beta = 1 rows of pool/rows.npz are Born draws, uniform weight; the targets (targets/out/rows.npz) cover the full 881287-row table (not a subsample), so no Horvitz-Thompson map is needed.
Row order checks: pool/rows.npz words == targets/out/rows.npz words (all rows); pool/rows.npz words[beta==1] == lnB_BK.npz words.  Bootstrap over the 640 chains (chain = task*4 + row%4), 200 resamples."""
import os, sys, json, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--nboot', type=int, default=200); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'
rows = np.load(f'{R}/pool/rows.npz'); tg = np.load(f'{R}/targets/out/rows.npz'); bk = np.load(f'{R}/sign_BK/lnB_BK.npz')
chk = dict(words_pool_eq_targets=bool(np.array_equal(rows['words'], tg['words'])), pool_row_is_arange=bool(np.array_equal(tg['pool_row'], np.arange(len(tg['pool_row'])))) if 'pool_row' in tg.files else None)
m = rows['beta'] == 1.0; chk['words_beta1_eq_lnB_BK'] = bool(np.array_equal(rows['words'][m], bk['words'])); chk['n_beta1'] = int(m.sum())
assert chk['words_pool_eq_targets'] and chk['words_beta1_eq_lnB_BK'], chk
wB = complex(*json.load(open(f'{R}/inputs/consts.json'))['w']); wK = complex(*json.load(open(f'{R}/consts/M1known/out/consts.json'))['w'])
sgn = lambda l, w: np.where(np.real(w * np.exp(1j * l.imag)) >= 0, 1, -1)
sB = sgn(bk['lnB_B'], wB); sK = sgn(bk['lnB_K'], wK)
if np.sum(sB * sK) < 0: sK = -sK; chk['K_flipped'] = True
dis = sB != sK; u1 = rows['u1'][m]; flip = u1 < 0; chain = rows['chain'][m]; n = m.sum()
chk['u1_finite'] = bool(np.isfinite(u1).all()); chk['alpha1'] = float(rows['alpha']); chk['E1'] = float(rows['E1'])
masks = {'flip': flip, 'disagree': dis, 'flip_and_disagree': flip & dis, 'flip_and_notdisagree': flip & ~dis, 'noflip_and_disagree': ~flip & dis}
def stats(idx):
    r = {k: float(np.mean(v[idx])) for k, v in masks.items()}
    r['disagree_after_flip'] = r['disagree'] - r['flip_and_disagree'] + r['flip_and_notdisagree']      # D of sgn(psi_1) vs sgn K: flips that cure remove, flips that spoil add
    r['indep_expect_flip_and_disagree'] = r['flip'] * r['disagree']
    return r
val = stats(np.arange(n)); uc, inv = np.unique(chain, return_inverse=True); nc = len(uc); o = np.argsort(inv); st = np.searchsorted(inv[o], np.arange(nc + 1)); gr = [o[st[k]:st[k + 1]] for k in range(nc)]
rng = np.random.default_rng(20261208); bs = [stats(np.concatenate([gr[k] for k in rng.integers(0, nc, nc)])) for _ in range(a.nboot)]
err = {k: float(np.std([b[k] for b in bs], ddof=1)) for k in val}
res = dict(n_rows=int(n), n_chains=int(nc), checks=chk, value=val, boot_err=err, counts={k: int(v.sum()) for k, v in masks.items()}, wB=[wB.real, wB.imag], wK=[wK.real, wK.imag])
# known case: a broken (shuffled-u1) flip set must give flip&disagree ~ flip*disagree
rs = np.random.default_rng(1).permutation(n); res['control_shuffled_flip_and_disagree'] = float(np.mean(flip[rs] & dis))
json.dump(res, open(f'{a.out}/flip_overlap.json', 'w'), indent=1)
for k in val: print(f'{k:34s} {val[k]:.4e} +- {err[k]:.2e}')
print(chk, res['counts'], 'control', res['control_shuffled_flip_and_disagree']); print('S3P_FLIP_OVERLAP DONE')
