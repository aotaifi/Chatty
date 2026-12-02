#!/usr/bin/env python3
"""Kbase_analyze.py RUNDIR [--selftest]: readout and gate of the 8x8 K baseline (PI approval 2026-12-02 item (i), STORAGE_PROBLEM.md).
RUNDIR/out/K_k/{E_mix.npy (post-burn blocks, E per site), progress.txt}, k = 0..7.
Mean = mean of the 8 chain means.  Errors (all per site):
  err_scatter = std(chain means, ddof=1)/sqrt(8)                      (7 dof; t_7 95% two-sided 2.36 also printed)
  err_tau     = sd_pooled * sqrt(2 tau / N)                           (sd_pooled = rms of chain sds, tau = mean integrated autocorrelation time in blocks, N = all post-burn blocks; as ansatz/code/tail_exponent.py section (3))
  err95       = err_tau * sqrt(1 + 1.645 d)                           (TAIL-AWARE 95% UPPER: sigma^2 taken at its 95% upper value; d = bootstrap relative sd of the block variance at the observed N,
                                                                       2000 resamples of the pooled centred blocks, seed 3 -- the error-of-error that tail_exponent.py scales as N^(2/a-1), here read at the observed N, so no exponent is needed)
  err_done    = max(err95, err_scatter)                               (trust the larger, as tail_exponent REPORT.md (3))
DONE-TEST (PI approval): err_done <= 5e-6 -> 'KBASE PASS (baseline)'; else 'KBASE FAIL (error reached X, no resubmission)'.
TAIL (as pair_analyze.py): per chain max |block - median| / MAD (MAD = median |block - median|, raw); reference: K fresh 23 MAD max (r8x8_pair), stage-1 K 3.3-6.5.  Printed with 'beyond 23 MAD' flag.
Also: tools/quotable.py series on the 8 chains (its verdict line), STOP_REASON per chain, REPRO against the three earlier K-type baselines.  Exit 0 except missing data (exit 2): the text is the gate."""
import sys, os, glob, subprocess
import numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
BAR, TAIL_REF = 5e-6, 23.0
BASE = {'K fresh (r8x8_pair, 564 blocks)': (-0.4989552, 3.6e-6), 'stage-1 K (K_theorie/out_r2)': (-0.4989382, 8.3e-6), 'M1 p=1 gfmc6 (m1_8x8)': (-0.498946, 5e-6)}


def mad_max(e):
    e = np.asarray(e, float); m = np.median(e); mad = np.median(np.abs(e - m))
    return float(np.max(np.abs(e - m)) / mad) if mad > 0 else float('inf')


def iat(x, c=5.0):
    """integrated autocorrelation time (blocks), Sokal window c=5; same as tail_exponent.iat."""
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]
    tau = np.cumsum(ac) - 0.5
    for m in range(1, n):
        if m >= c * tau[m]: return max(tau[m], 0.5)
    return max(tau[-1], 0.5)


def errors(ch, nboot=2000):
    m = np.array([c.mean() for c in ch]); n = len(m); N = int(sum(len(c) for c in ch))
    sd = float(np.sqrt(np.mean([c.var(ddof=1) for c in ch]))); tau = float(np.mean([iat(c) for c in ch]))
    err_tau = sd * np.sqrt(2 * tau / N)
    x = np.concatenate([c - c.mean() for c in ch]); rng = np.random.default_rng(3)
    bs = np.array([np.var(rng.choice(x, len(x)), ddof=1) for _ in range(nboot)]); d = float(np.std(bs) / np.mean(bs))
    err95 = float(err_tau * np.sqrt(1 + 1.645 * d)); err_sc = float(np.std(m, ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
    return dict(n=n, N=N, mean=float(m.mean()), means=m.tolist(), sd=sd, tau=tau, err_tau=float(err_tau), d=d, err95=err95, err_scatter=err_sc,
                err_done=float(max(err95, err_sc)), kurt=float((x ** 4).mean() / x.var() ** 2), blocks=[len(c) for c in ch], mad=[mad_max(c) for c in ch])


def load(rundir):
    ch = []
    for d in sorted(glob.glob(f'{rundir}/out/K_[0-9]')):
        if os.path.exists(d + '/E_mix.npy'): ch.append(np.load(d + '/E_mix.npy'))
    return ch


def stop_reasons(rundir):
    out = []
    for d in sorted(glob.glob(f'{rundir}/out/K_[0-9]')):
        try: ls = [l for l in open(d + '/progress.txt') if 'STOP_REASON' in l]
        except OSError: ls = []
        out.append(' '.join(ls[-1].split('STOP_REASON:')[1].split()[:3]) if ls else '?')
    return out


def report(rundir, quiet_quotable=False):
    ch = load(rundir)
    if len(ch) < 4: print(f'NO DATA: {len(ch)} K chains with E_mix.npy in {rundir}/out (need >= 4)'); sys.exit(2)
    r = errors(ch)
    print(f'K BASELINE 8x8: E/site = {r["mean"]:.7f} +- {r["err_done"]:.1e} (err_done = max(err95, err_scatter)); {r["n"]} chains, post-burn blocks {r["blocks"]} (N = {r["N"]})')
    print('  chain means ' + ' '.join(f'{x:.7f}' for x in r['means']))
    print(f'  err_scatter {r["err_scatter"]:.2e} (7 dof, x t_7 2.36 = {2.36 * r["err_scatter"]:.2e} for 95%) | err_tau {r["err_tau"]:.2e} (sd {r["sd"]:.2e}/block, tau {r["tau"]:.2f} blocks, kurtosis {r["kurt"]:.0f}) | bootstrap rel sd of sigma^2 d = {r["d"]:.2f} -> err95 (tail-aware 95% upper) {r["err95"]:.2e}')
    fs = []
    for i, c in enumerate(ch): f = f'{rundir}/_series_K_{i}.npy'; np.save(f, c); fs.append(f)
    q = subprocess.run(['python3', '/project/theorie/a/A.Otaifi/tools/quotable.py', 'series'] + fs + ['--name', 'E_mix/site K baseline (8x8, two-swap, 8 chains)'], capture_output=True, text=True)
    print('  quotable.py K: ' + (q.stdout.strip().splitlines() or ['(no output) ' + q.stderr[-200:]])[0]); print('  STOP_REASON: ' + '; '.join(stop_reasons(rundir)))
    print('TAIL (max |block - median|/MAD per chain): ' + ' '.join(f'{x:.1f}' for x in r['mad']) + f' | reference K fresh 23: ' + ('none beyond' if max(r['mad']) <= TAIL_REF else 'BEYOND 23 MAD (max %.1f)' % max(r['mad'])))
    for nm, (m, e) in BASE.items():
        dd = r['mean'] - m; s = float(np.hypot(r['err_done'], e)); print(f'REPRO vs {nm} {m:.7f}({e * 1e7:.0f}e-7 units: {e:.1e}): diff {dd:+.2e}, sigma_combined {s:.1e} ({dd / s:+.2f} sigma)')
    ok = r['err_done'] <= BAR
    print('VERDICT_KBASE ' + (f'KBASE PASS (baseline: err_done {r["err_done"]:.2e} <= 5e-6; E = {r["mean"]:.7f})' if ok else f'KBASE FAIL (error reached {r["err_done"]:.2e} > 5e-6 per site; report it, no resubmission)'))
    return r


def selftest():
    import tempfile
    rng = np.random.default_rng(5)
    def mk(root, n, sd, heavy=False):
        for k in range(8):
            d = f'{root}/out/K_{k}'; os.makedirs(d)
            e = -0.49895 + sd * rng.standard_normal(n)
            if heavy: e = e + sd * 5 * (rng.pareto(1.2, n) * (rng.random(n) < 0.05)) * rng.choice([-1, 1], n)
            np.save(d + '/E_mix.npy', e); open(d + '/progress.txt', 'w').write('STOP_REASON: bar reached x\n')
    for name, n, sd, hv, exp in (('pass', 190, 1.4e-4, False, 'KBASE PASS'), ('short', 40, 1.4e-4, False, 'KBASE FAIL'), ('heavy', 190, 1.4e-4, True, 'KBASE FAIL')):
        r = tempfile.mkdtemp(); mk(r, n, sd, hv); out = subprocess.run([sys.executable, __file__, r], capture_output=True, text=True).stdout
        line = [l for l in out.splitlines() if l.startswith('VERDICT_KBASE')][0]; print(name, '->', line); assert exp in line, (name, out)
    # known case: the four K fresh chains of r8x8_pair reproduce tail_exponent.py's K fresh numbers (err_tau 7.29e-6, scatter 3.64e-6, mean -0.4989546)
    P = '/scratch/a/A.Otaifi/j1j2_runs/r8x8_pair/out'
    if os.path.isdir(P):
        import json
        ch = []
        for i in range(4):
            d = f'{P}/K_{i}'; ch.append(np.load(d + '/E_mix.npy'))
        r = errors(ch); print('known K fresh: err_tau %.3e (tail_exponent 7.293e-06), scatter(4 chains) %.3e (3.645e-06), d %.2f, err95 %.2e' % (r['err_tau'], r['err_scatter'], r['d'], r['err95']))
    print('SELFTEST OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest()
    else: report(sys.argv[1])
