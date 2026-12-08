#!/usr/bin/env python3
"""s3p_targets.py OUTDIR [--params P] [--poolraw DIR] [--ntask 160] [--chunk 500] [--known N] [--limit N] [--w 1.0]
E_L of B_0 = rb8_prod params_00100 on the pool rows (the 8x8 B_0-pool of r8x8_poor; analogue of s1_targets.py of r8x8_stage1, with B_0 not hard-wired and without the per-row lemma inputs lr/sg, which the stored loop's later targets rebuild).
ROW TABLE (as s1_targets/s1_weights for M1): decade d = floor((2 lnB - med2)/ln 10), med2 = median of 2 lnB over the beta = 1 draws of the pool.
  src 1 BULK : beta = 1 draws with d >= -1 (Born draws; 'chain' = 0);  src 0 TAIL : draws of the rungs beta = 1 (chain 0) and 0.5 (chain 1) with d <= -2 (pool rows of the tempered ladder, the analogue of pool_s2b).
  ho = held-out flag by orbit hash (orb*golden >> 40 mod 8 == 0, ~1/8 of the rows; the orbit key keeps symmetry-equivalent configs on one side).
PER ROW (one pp2_lemma.one_swap_ratios call, f64): lBre = Re ln B_0(x); ELc = D0 + sum_b H_b r_b (complex local energy of B_0, r_b = B_0(y_b)/B_0(x)); EL = D0 + sum_b H_b s(x)s(y_b)|r_b| (the real guide g = sgn(M1-convention)|B_0| E_L, s = sgn Re[w e^{i Im ln B_0}], s1_8x8_lib.M1SignLocal);
  minmargin = min over rows' sign margins |Re[w e^{i(Im lB + arg r_b)}|; nclip.  w from consts.json (B_0's stage-A phase, not +-1 at step 100: the guide is v = Re[w psi]); margin must stay >> 1e-8 (the guard of M1SignLocal).
KNOWN CASE (--known N, runs first, same code path): the first N rows of r8x8_stage1/S1/targets (M1 = params_final.npz, its words, its stored EL.npy from s1_targets.py) must be reproduced to 1e-9 relative by this code with M1's params and w;
  BROKEN: the same rows with B_0's params must differ (max |dEL| > 1e-3).  Result known.json; a FAIL stops the job before the production rows.
Output: OUTDIR/rows.npz (arrays of the row table + EL, ELc re/im, lBre, nclip, margins), progress.json, targets.log; last line 'S3P_TARGETS DONE n=...'."""
import os, sys, json, time, argparse, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); ap.add_argument('--poolraw', default='/scratch/a/A.Otaifi/j1j2_runs/r8x8_poor/pool_raw')
ap.add_argument('--ntask', type=int, default=160); ap.add_argument('--chunk', type=int, default=500); ap.add_argument('--known', type=int, default=0); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--consts', default='/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor/inputs/consts.json', help='B_0 consts.json: the phase w of the real guide v = Re[w psi] is read from it')
ap.add_argument('--log_every', type=int, default=20); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import s1_8x8_lib as S
import pp2_lemma as PL
import jax
log = lambda m: (print(m, flush=True), open(f'{a.out}/targets.log', 'a').write(m + '\n'))
M1P = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'; M1S1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'
w_c = complex(*json.load(open(a.consts))['w']); assert abs(abs(w_c) - 1) < 1e-9

def el_rows(p, w, words, chunk):
    """words (n,) uint64 -> dict(EL, ELc (complex), lBre, nclip, margin) with the B_0 given by PP2 object p."""
    n = len(words); EL = np.zeros(n); ELc = np.zeros(n, np.complex128); lBre = np.zeros(n); nclip = np.zeros(n, np.int32); mar = np.zeros(n); m1 = S.M1SignLocal(p, w)
    for i in range(0, n, chunk):
        j = min(n, i + chunk); X = S.unpack_words(words[i:j]).astype(np.float64)
        lB, r = PL.one_swap_ratios(p, X, 'f64', walker_chunk=chunk, return_logB=True); lB = np.asarray(lB); r = np.asarray(r)
        lr, sg, ncl = S.inputs_from_lemma(X, lB, r, m1); D0 = S.D0_of(X)
        EL[i:j] = D0 + (S.HW[None, :] * sg.astype(np.float64) * np.exp(lr)).sum(1); ELc[i:j] = D0 + (S.HW[None, :] * r).sum(1); lBre[i:j] = lB.real; nclip[i:j] = ncl
        valid = X[:, S.BI] != X[:, S.BJ]; ph = np.imag(lB)[:, None] + np.angle(r); mm = np.abs(np.real(w * np.exp(1j * ph))); mm = np.where(valid, mm, np.inf).min(1)
        mm = np.minimum(mm, np.abs(np.real(w * np.exp(1j * np.imag(lB))))); mar[i:j] = mm
    return dict(EL=EL, ELc=ELc, lBre=lBre, nclip=nclip, margin=mar, fallback=m1.n_fallback, checked=m1.n_checked)

t0 = time.time(); pB = PL.PP2.from_rbmpp_npz(a.params); pM = PL.PP2.from_rbmpp_npz(M1P); psha = S.sha256(a.params)
log(f'[s3p_targets] start {time.ctime()} host {os.uname().nodename} devices {jax.devices()} params {a.params} sha {psha[:12]} w {w_c}')
if a.known:
    ww = np.load(f'{M1S1}/words.npy', mmap_mode='r'); ref = np.load(f'{M1S1}/EL.npy', mmap_mode='r'); rng = np.random.default_rng(7); ix = np.sort(rng.choice(len(ww), a.known, replace=False))
    W = np.asarray(ww[ix]); R = np.asarray(ref[ix]); wM1 = complex(*json.load(open('/scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/consts.json'))['w'])
    true = el_rows(pM, wM1, W, a.chunk); bad = el_rows(pB, wM1, W, a.chunk)
    d_true = float(np.max(np.abs(true['EL'] - R) / np.maximum(1.0, np.abs(R)))); d_bad = float(np.max(np.abs(bad['EL'] - R)))
    ok = d_true < 1e-9 and d_bad > 1e-3; json.dump(dict(n=a.known, max_rel_diff_true=d_true, max_abs_diff_broken=d_bad, ok=bool(ok), w_M1=[wM1.real, wM1.imag]), open(f'{a.out}/known.json', 'w'), indent=1)
    log(f'[s3p_targets] KNOWN CASE on {a.known} M1 rows of r8x8_stage1/S1/targets: this code with M1 params: max rel |EL - stored EL| = {d_true:.3e} (bar 1e-9); broken (B_0 params, same words): max |dEL| = {d_bad:.3e} (must be > 1e-3): {"PASS" if ok else "FAIL"}')
    if not ok: sys.exit('known case FAILED')
# ---- row table
W_, L_, B_, C_, T_, O_, K_ = [], [], [], [], [], [], []
for t in range(1, a.ntask + 1):
    q = np.load(f'{a.poolraw}/out_{t}.npz'); assert str(q['params_sha']) == psha, f'params sha of file {t}'
    W_.append(q['words']); L_.append(q['lnB']); B_.append(q['beta']); C_.append(q['chain']); T_.append(q['tblock']); O_.append(q['orb']); K_.append(np.full(len(q['words']), t, np.int16))
words, lnB, beta, chain, tblock, orb, task = [np.concatenate(x) for x in (W_, L_, B_, C_, T_, O_, K_)]
med2 = float(np.median(2.0 * lnB[beta == 1.0])); dec = np.floor((2.0 * lnB - med2) / S.LN10).astype(np.int64)
rung = np.where(beta == 1.0, 0, 1).astype(np.int8); src = np.where((beta == 1.0) & (dec >= -1), 1, 0).astype(np.int8); sel = np.nonzero(((beta == 1.0) & (dec >= -1)) | (dec <= -2))[0]
if a.limit: sel = sel[:a.limit]
n = len(sel); h = (orb[sel].view(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40); ho = (h % np.uint64(8)) == 0
R_ = dict(words=words[sel], lnB=lnB[sel], beta=beta[sel], rung=rung[sel], src=src[sel], dec=dec[sel], ho=ho, orb=orb[sel], task=task[sel], chain=chain[sel], tblock=tblock[sel], pool_row=sel.astype(np.int64))
log(f'[s3p_targets] pool rows {len(words)} (beta=1 {int((beta == 1).sum())}, beta=.5 {int((beta == 0.5).sum())}); med2 {med2:.5f}; selected {n}: bulk {int((R_["src"] == 1).sum())}, tail {int((R_["src"] == 0).sum())}; ho {int(ho.sum())}; decade counts beta=1 {dict(zip(*[x.tolist() for x in np.unique(dec[beta == 1.0], return_counts=True)]))}')
EL = np.zeros(n); ELc = np.zeros(n, np.complex128); lBre = np.zeros(n); nclip = np.zeros(n, np.int32); mar = np.zeros(n); pr = f'{a.out}/progress.json'; done = 0; ck = f'{a.out}/ckpt.npz'
if os.path.exists(ck) and os.path.exists(pr):
    c = np.load(ck); EL, ELc, lBre, nclip, mar = c['EL'], c['ELc'], c['lBre'], c['nclip'], c['mar']; done = json.load(open(pr))['done']; log(f'[s3p_targets] resume from {done}')
tl = time.time(); nd0 = done; k = 0; fb = 0; chk = 0
for i in range(done, n, a.chunk):
    j = min(n, i + a.chunk); o = el_rows(pB, w_c, R_['words'][i:j], a.chunk); EL[i:j] = o['EL']; ELc[i:j] = o['ELc']; lBre[i:j] = o['lBre']; nclip[i:j] = o['nclip']; mar[i:j] = o['margin']; fb += o['fallback']; chk += o['checked']; k += 1
    if k % a.log_every == 0 or j == n:
        np.savez(ck + '.tmp.npz', EL=EL, ELc=ELc, lBre=lBre, nclip=nclip, mar=mar); os.replace(ck + '.tmp.npz', ck); json.dump(dict(done=j, sec=time.time() - t0), open(pr, 'w'))
        log(f'[s3p_targets] PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s calls_per_s {(j - nd0) / (time.time() - tl):.1f} guard {fb}/{chk}')
np.savez(f'{a.out}/rows.npz', EL=EL, ELre=ELc.real, ELim=ELc.imag, lBre_recomp=lBre, nclip=nclip, margin=mar, med2=med2, params_sha=psha, w_re=w_c.real, w_im=w_c.imag, **R_)
bad = int((~np.isfinite(EL)).sum() + (~np.isfinite(ELc)).sum()); dl = float(np.abs(lBre - R_['lnB']).max())
log(f'S3P_TARGETS DONE n={n} sec={time.time() - t0:.0f} nonfinite={bad} max|lBre-pool lnB|={dl:.2e} min_margin={mar.min():.4f} clipped_rows={int((nclip > 0).sum())} guard={fb}/{chk}')
