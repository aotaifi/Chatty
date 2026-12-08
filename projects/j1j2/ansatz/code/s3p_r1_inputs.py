#!/usr/bin/env python3
"""s3p_r1_inputs.py RUN [--params P] [--chunk 500] [--limit N] [--broken]: the d-net inputs of B_0 = rb8_prod params_00100 (lr = ln|B_0(y_b)/B_0(x)| with B_0's own sign rule, sg, s3_lib.TGuide.inputs / s1_8x8_lib.inputs_from_lemma, the same call as
s3p_targets.py's E_L pass) on the 450,185 subsample rows, for the round-1 copy fit.  Output RUN/fit_r1/inputs/{lr.npy float32, sg.npy int8, words.npy uint64} at POOL length (881,287; s3_fit indexes them with the subsample idx; rows outside it stay 0), resumable (progress.json).
KNOWN CASE inside the pass: E_L recomputed from (lr, sg) = D0 + sum_b HW_b sg exp(lr) must equal targets/out/rows.npz EL on every row (rel 1e-9; it is the same code path).  --broken: lr rows rolled by one: must FAIL that check.
Last line 'S3P_R1_INPUTS DONE ...'."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); ap.add_argument('--chunk', type=int, default=500); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--broken', action='store_true'); ap.add_argument('--out', default=''); a = ap.parse_args()
R = a.run; OUT = a.out or f'{R}/fit_r1/inputs'; os.makedirs(OUT, exist_ok=True)
import s1_8x8_lib as S, pp2_lemma as PL, jax
log = lambda m: (print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True), open(f'{OUT}/inputs.log', 'a').write(m + '\n'))
Z = np.load(f'{R}/targets/out/rows.npz'); idx = np.load(f'{R}/inputs/sub450k.npz')['idx']; w = complex(*json.load(open(f'{R}/inputs/consts.json'))['w']); N = len(Z['words'])
if a.limit: idx = idx[:a.limit]
n = len(idx); words = Z['words']; EL_ref = Z['EL']
mm = lambda nm, dt, sh: np.lib.format.open_memmap(f'{OUT}/{nm}.npy', mode=('r+' if os.path.exists(f'{OUT}/{nm}.npy') else 'w+'), dtype=dt, shape=sh)
LR = mm('lr', np.float32, (N, S.NB)); SG = mm('sg', np.int8, (N, S.NB)); WD = mm('words', np.uint64, (N,))
pr = f'{OUT}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) and not a.limit else 0
p = PL.PP2.from_rbmpp_npz(a.params); m1 = S.M1SignLocal(p, w); log(f'start host {os.uname().nodename} devices {jax.devices()} rows {n} resume {done} broken {a.broken}')
t0 = time.time(); worst = 0.0; k = 0
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); ix = idx[i:j]; X = S.unpack_words(words[ix]).astype(np.float64)
    lB, r = PL.one_swap_ratios(p, X, 'f64', walker_chunk=a.chunk, return_logB=True); lB = np.asarray(lB); r = np.asarray(r)
    lr, sg, ncl = S.inputs_from_lemma(X, lB, r, m1); lr = np.asarray(lr); sg = np.asarray(sg)
    if a.broken: lr = np.roll(lr, 1, axis=0)
    el = S.D0_of(X) + (S.HW[None, :] * sg.astype(np.float64) * np.exp(lr)).sum(1); ref = EL_ref[ix]
    worst = max(worst, float(np.max(np.abs(el - ref) / np.maximum(1.0, np.abs(ref)))))
    if worst > 1e-9: log(f'FAIL known-case: E_L from inputs != rows.npz EL, rel {worst:.3e} at chunk {i}:{j}'); sys.exit(7)
    LR[ix] = lr.astype(np.float32); SG[ix] = sg.astype(np.int8); WD[ix] = words[ix]; k += 1
    if k % 20 == 0 or j == n:
        for v in (LR, SG, WD): v.flush()
        if not a.limit: json.dump(dict(done=j), open(pr, 'w'))
        log(f'PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s rows_per_s {(j - done) / (time.time() - t0):.1f} worst_rel_EL {worst:.2e}')
for v in (LR, SG, WD): v.flush()
log(f'S3P_R1_INPUTS DONE n={n} sec={time.time() - t0:.0f} worst_rel_EL_from_inputs={worst:.3e} max|lr|={float(np.abs(np.asarray(LR[idx[:2000]])).max()):.2f}')
