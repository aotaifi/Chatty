"""flipreach.py: STORAGE_PROBLEM.md 'LAP-2 SIGNED COPY LOSS (B), DESIGN' ITEM 1: can one added term flip the target's round-0 sign flips?
usage: python flipreach.py RUNDIR            (GPU: complex ln B_0 of every S1 row by pp2_lemma.logB, known-case gate, then the analysis)
       python flipreach.py --gate RUNDIR     (prints FLIPREACH_GATE PASS|FAIL from RUNDIR/result.json)
Rows = S1/targets (1324237; c1, EL, D0, lr, sg stored; weights S1/fit_lin_s1/weights.npz Wtr (train rows) / Who (held-out rows)).
F = {u = 1 + alpha (EL - E) < 0}.  delta(x) = |Re[w B_0]|/|B_0| = |cos(Im lnB + arg w)|.
Born weight of row x (kept bonds of g that x's flip makes violating: sg_b = -1 since H_b > 0): BW_x = W_x * sum_kept 4 H_b / |u_x|  (rows carry density a^2 |u|, so sum_x a_x^2 f = sum_rows W f / |u|; main);
  variant BWu = W_x * sum_kept 4 H_b (no 1/|u|).  Shares are ratios within a class, so the overall normalisation cancels."""
import os, sys, json, time
import numpy as np
S1C = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1'
T = f'{S1C}/targets'
LAM = (0.05, 0.1, 0.3)


def gate(rd):
    r = json.load(open(f'{rd}/result.json')); g = r['gate']
    ok = all(g['ok'].values())
    print(f"FLIPREACH_GATE {'PASS' if ok else 'FAIL'} " + ' '.join(f'{k}={v}' for k, v in g['ok'].items()) + f" | reim_maxdiff={g['lemma_vs_logB_delta_maxdiff']:.2e} ph_maxdiff={g['lemma_vs_logB_phase_maxdiff']:.2e} Re_pool_maxdiff={g['Re_vs_pool_maxdiff']:.2e} flip_agree={g['flip_agree']}/{g['flip_n']} EL_maxrel={g['EL_maxrel']:.2e} broken_delta_maxdiff={g['broken_delta_maxdiff']:.2e}")
    sys.exit(0 if ok else 1)


def wq(x, w, qs):
    o = np.argsort(x); cw = np.cumsum(w[o]); cw /= cw[-1]; return [float(x[o][min(np.searchsorted(cw, q), len(x) - 1)]) for q in qs]


def analyse(rd, th, lib):
    EL = np.load(f'{T}/EL.npy'); D0 = np.load(f'{T}/D0.npy'); sg = np.load(f'{T}/sg.npy', mmap_mode='r'); z = np.load(f'{S1C}/fit_lin_s1/weights.npz')
    Wtr, Who, ho = z['Wtr'], z['Who'], z['ho']; src = np.load(f'{T}/src.npy')
    alpha, E, w = lib.load_consts(); HW = lib.HW
    u = 1 + alpha * (EL - E); F = u < 0; delta = np.abs(np.real(w * np.exp(1j * th)))
    kept = np.zeros(len(EL))
    for i in range(0, len(EL), 100000):
        s = np.asarray(sg[i:i + 100000]); kept[i:i + 100000] = ((s == -1) * (4 * HW[None, :])).sum(1)
    out = dict(n=int(len(EL)), n_F=int(F.sum()), frac_F=float(F.mean()), alpha=alpha, E=E, w=[w.real, w.imag], F_src_counts={int(s): int((F & (src == s)).sum()) for s in (0, 1)})
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    for name, W in (('train', Wtr), ('heldout', Who)):
        m = (~ho) if name == 'train' else ho
        BW = W * kept / np.abs(u); BWu = W * kept; res = dict(W_F=float(W[F].sum()), n_F=int((F & m).sum()), n_rest=int((~F & m).sum()), BW_F_over_total=float(BW[F].sum() / BW.sum()), BWu_F_over_total=float(BWu[F].sum() / BWu.sum()))
        for cls, c in (('F', F & m), ('rest', ~F & m)):
            d = delta[c]; ww = W[c]
            res[f'delta_{cls}'] = dict(unweighted_q=[float(x) for x in np.quantile(d, qs)] if len(d) else None, W_q=wq(d, ww, qs) if ww.sum() > 0 else None, mean=float(d.mean()) if len(d) else None, qs=qs)
            for lm in LAM:
                win = c & (delta < lm)
                res[f'share_{cls}_{lm}'] = dict(rows=float(win.sum() / max(c.sum(), 1)), W=float(W[win].sum() / max(W[c].sum(), 1e-300)), BW=float(BW[win].sum() / max(BW[c].sum(), 1e-300)), BWu=float(BWu[win].sum() / max(BWu[c].sum(), 1e-300)))
        for lm in LAM:  # precision: within the window, share of weight that is a flip
            win = (delta < lm) & m
            res[f'window_flip_fraction_{lm}'] = dict(W=float(W[win & F].sum() / max(W[win].sum(), 1e-300)), BW=float(BW[win & F].sum() / max(BW[win].sum(), 1e-300)))
        out[name] = res
    return out


def main(rd):
    import jax
    jax.config.update('jax_enable_x64', True)
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{S1C}/code')
    import s1_8x8_lib as S, pp2_lemma as PL
    t0 = time.time(); log = lambda m: print(m, flush=True)
    log(f'[flipreach] start {time.ctime()} host {os.uname().nodename} devices {jax.devices()}')
    words = np.load(f'{T}/words.npy'); lnBp = np.load(f'{T}/lnB.npy'); n = len(words); alpha, E, w = S.load_consts(); p = S.load_B0()
    mm = np.lib.format.open_memmap(f'{rd}/lnB_c.npy', mode=('r+' if os.path.exists(f'{rd}/lnB_c.npy') else 'w+'), dtype=np.complex128, shape=(n,))
    pr = f'{rd}/progress.json'; done = json.load(open(pr))['done'] if os.path.exists(pr) else 0; CH = 2048; tl = time.time(); d0 = done; k = 0
    for i in range(done, n, CH):
        j = min(n, i + CH); X = S.unpack_words(words[i:j]).astype(np.float64); mm[i:j] = np.asarray(PL.logB(p, X, 'f64', chunk=CH)); k += 1
        if k % 20 == 0 or j == n:
            mm.flush(); json.dump(dict(done=j), open(pr, 'w')); log(f'[flipreach] PROGRESS {j}/{n} rows elapsed {time.time() - t0:.0f}s rows_per_s {(j - d0) / (time.time() - tl):.1f}')
    mm.flush(); json.dump(dict(done=n, final=1), open(pr, 'w')); lB = np.array(mm); th = np.imag(lB)
    # ---- known-case gate
    EL = np.load(f'{T}/EL.npy'); D0 = np.load(f'{T}/D0.npy'); u = 1 + alpha * (EL - E); F = u < 0; rng = np.random.default_rng(7)
    ok = {}; g = {}
    g['Re_vs_pool_maxdiff'] = float(np.abs(lB.real - lnBp).max()); ok['Re_vs_pool_1e-8'] = bool(g['Re_vs_pool_maxdiff'] <= 1e-8)
    ix = np.sort(np.concatenate([rng.choice(np.nonzero(F)[0], 100, replace=False), rng.choice(np.nonzero(~F)[0], 100, replace=False)]))
    X = S.unpack_words(words[ix]).astype(np.float64); lB2, r2 = PL.one_swap_ratios(p, X, 'f64', walker_chunk=100, return_logB=True); lB2 = np.asarray(lB2)
    ph = np.angle(np.exp(1j * (np.imag(lB2) - th[ix]))); g['lemma_vs_logB_phase_maxdiff'] = float(np.abs(ph).max())
    dl = np.abs(np.real(w * np.exp(1j * np.imag(lB2)))); dg = np.abs(np.real(w * np.exp(1j * th[ix]))); g['lemma_vs_logB_delta_maxdiff'] = float(np.abs(dl - dg).max())
    ok['delta_lemma_vs_logB_1e-10'] = bool(g['lemma_vs_logB_delta_maxdiff'] <= 1e-10)
    g['broken_delta_maxdiff'] = float(np.abs(np.abs(np.imag(w * np.exp(1j * th[ix]))) - dl).max()); ok['broken_sin_delta_misses'] = bool(g['broken_delta_maxdiff'] > 1e-3)
    # flips from a direct E_L evaluation (swapped configurations through logB, no ratios) on 100 rows (50 F, 50 rest)
    jx = np.concatenate([rng.choice(np.nonzero(F)[0], 50, replace=False), rng.choice(np.nonzero(~F)[0], 50, replace=False)]); Xj = S.unpack_words(words[jx]).astype(np.float64); agree = 0; mrel = 0.0
    for a_, row in enumerate(Xj):
        valid = np.nonzero(row[S.BI] != row[S.BJ])[0]; Y = np.repeat(row[None], len(valid), 0); ar = np.arange(len(valid))
        Y[ar, S.BI[valid]] = row[S.BJ[valid]]; Y[ar, S.BJ[valid]] = row[S.BI[valid]]
        lBy = np.asarray(PL.logB(p, Y, 'f64')); lBx = lB[jx[a_]]; sx = np.sign(np.real(w * np.exp(1j * np.imag(lBx)))); sy = np.sign(np.real(w * np.exp(1j * np.imag(lBy))))
        ELd = S.D0_of(row[None])[0] + (S.HW[valid] * sx * sy * np.exp(np.real(lBy - lBx))).sum(); ud = 1 + alpha * (ELd - E)
        agree += int((ud < 0) == F[jx[a_]]); mrel = max(mrel, abs(ELd - EL[jx[a_]]) / max(abs(EL[jx[a_]]), 1.0))
    g['flip_agree'] = agree; g['flip_n'] = 100; g['EL_maxrel'] = float(mrel); ok['flips_direct_EL_100of100'] = bool(agree == 100); ok['EL_direct_1e-8'] = bool(mrel < 1e-8)
    g['ok'] = ok; log(f'[flipreach] gate {g}')
    res = analyse(rd, th, S); res['gate'] = g; res['sec'] = time.time() - t0; res['rows_with_nonfinite_lnB'] = int((~np.isfinite(lB)).sum())
    json.dump(res, open(f'{rd}/result.json', 'w'), indent=1); log(f"FLIPREACH DONE n={n} nF={res['n_F']} sec={time.time() - t0:.0f}")


if __name__ == '__main__':
    if sys.argv[1] == '--gate': gate(sys.argv[2])
    else: main(sys.argv[1])
