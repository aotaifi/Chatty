#!/usr/bin/env python3
"""sign_analyze.py RUNDIR [--EK E_K_per_site] [--selftest]: readout of the 8x8 sign test (STORAGE_PROBLEM.md 'PI APPROVAL 2026-12-02' item (ii)): arms SN = sgn(M1) sgn(u) |B_0| and P0 = sgn(M1)|B_0|, 4 chains each.
RUNDIR/out/{SN,P0}_k/{E_mix.npy (post-burn blocks, per site), progress.txt}, k = 0..3.  Prints, per arm: mean of the 4 chain means, chain-scatter error, tau-formula error sd sqrt(2 tau / N) and the TAIL-AWARE error
  (sd^2 at its 95% upper value from a moving-block bootstrap, block length 10, 400 replicas: the same correction as tail_exponent.py, since the block variance has index a ~ 2 and its estimate is itself uncertain);
per chain TAIL = max |block - median| / MAD (raw MAD; K fresh read 6.4-23.4, P0 stage 1 -); D = E_SN - E_P0 with the quadrature of the arms' errors (scatter, tau, tail-aware);
DONE-TEST: tail-aware error of D <= 7e-6 (a miss is reported as reached, not resubmitted); with --EK the flip share f = D / (E_K - E_P0) and its error (E_K error taken as given, 0 if not passed as --EKerr).
Also prints quotable.py series per arm and the STOP_REASON of every chain.  Exit 0 except missing data (2)."""
import sys, os, glob, subprocess
import numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
BAR = 7e-6


def load(rundir, arm):
    return [np.load(d + '/E_mix.npy') for d in sorted(glob.glob(f'{rundir}/out/{arm}_[0-9]')) if os.path.exists(d + '/E_mix.npy')]


def mad_max(e):
    m = np.median(e); mad = np.median(np.abs(e - m)); return float(np.max(np.abs(e - m)) / mad) if mad > 0 else float('inf')


def iat(x, c=5.0):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]; tau = np.cumsum(ac) - 0.5
    for m in range(1, n):
        if m >= c * tau[m]: return max(tau[m], 0.5)
    return max(tau[-1], 0.5)


def upper_var(chains, L=10, R=400, seed=5):
    """95% upper value of the pooled block variance: moving-block bootstrap within each chain (block length L), mean over chains of var, 95th percentile."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(R):
        vs = []
        for c in chains:
            n = len(c); nb = -(-n // L); st = rng.integers(0, max(n - L, 1), nb); x = np.concatenate([c[s:s + L] for s in st])[:n]; vs.append(x.var(ddof=1))
        out.append(np.mean(vs))
    return float(np.percentile(out, 95))


def arm(chains):
    m = np.array([c.mean() for c in chains]); nc = len(m); N = sum(len(c) for c in chains)
    var = float(np.mean([c.var(ddof=1) for c in chains])); tau = float(np.mean([iat(c) for c in chains])); vup = upper_var(chains)
    return dict(n=nc, N=N, mean=float(m.mean()), err_scatter=float(np.std(m, ddof=1) / np.sqrt(nc)) if nc > 1 else float('nan'), sd=float(np.sqrt(var)), tau=tau,
                err_tau=float(np.sqrt(2 * tau * var / N)), err_tail=float(np.sqrt(2 * tau * vup / N)), means=m.tolist(), blocks=[len(c) for c in chains], mad=[mad_max(c) for c in chains])


def stop_reasons(rundir, a):
    out = []
    for d in sorted(glob.glob(f'{rundir}/out/{a}_[0-9]')):
        try: ls = [l for l in open(d + '/progress.txt') if 'STOP_REASON' in l]
        except OSError: ls = []
        out.append(' '.join(ls[-1].split('STOP_REASON:')[1].split()[:3]) if ls else '?')
    return out


def main(rundir, EK=None, EKerr=0.0):
    ch = {a: load(rundir, a) for a in ('SN', 'P0')}
    if min(len(v) for v in ch.values()) < 2: print(f'NO DATA: SN chains {len(ch["SN"])}, P0 chains {len(ch["P0"])} in {rundir}/out'); sys.exit(2)
    v = {a: arm(ch[a]) for a in ch}
    for a in ('SN', 'P0'):
        x = v[a]; print(f'ARM {a}: E/site = {x["mean"]:.7f}; error chain scatter {x["err_scatter"]:.1e}, tau-formula {x["err_tau"]:.1e}, TAIL-AWARE (95% upper sd) {x["err_tail"]:.1e}; {x["n"]} chains, post-burn blocks {x["blocks"]}, sd/block {x["sd"]:.2e}, tau {x["tau"]:.2f}; chain means ' + ' '.join(f'{y:.7f}' for y in x['means']))
        fs = []
        for i, c in enumerate(ch[a]): f = f'{rundir}/_series_{a}_{i}.npy'; np.save(f, c); fs.append(f)
        q = subprocess.run(['python3', '/project/theorie/a/A.Otaifi/tools/quotable.py', 'series'] + fs + ['--name', f'E_mix/site {a} (8x8 sign test)'], capture_output=True, text=True)
        print(f'  quotable.py {a}: ' + (q.stdout.strip().splitlines() or ['(no output) ' + q.stderr[-200:]])[0]); print(f'  STOP_REASON {a}: ' + '; '.join(stop_reasons(rundir, a)))
    print('TAIL (max |block - median|/MAD per chain; K fresh 6.4-23.4): SN ' + ' '.join(f'{y:.1f}' for y in v['SN']['mad']) + ' | P0 ' + ' '.join(f'{y:.1f}' for y in v['P0']['mad']))
    D = v['SN']['mean'] - v['P0']['mean']; e = {k: float(np.hypot(v['SN'][k], v['P0'][k])) for k in ('err_scatter', 'err_tau', 'err_tail')}
    print(f'DIFF: E_SN - E_P0 = {D:.3e} per site; error scatter {e["err_scatter"]:.1e}, tau {e["err_tau"]:.1e}, TAIL-AWARE {e["err_tail"]:.1e} (bar {BAR:.0e})')
    print(f'DONE-TEST tail-aware error of D <= {BAR:.0e}: ' + ('PASS' if e['err_tail'] <= BAR else f'NOT REACHED ({e["err_tail"]:.1e}); report the error reached, no resubmission'))
    if EK is not None:
        g = EK - v['P0']['mean']; f = D / g; ef = abs(f) * np.hypot(e['err_tail'] / D if D else 0.0, np.hypot(v['P0']['err_tail'], EKerr) / g)
        print(f'FLIP SHARE f = (E_SN - E_P0)/(E_K - E_P0) = {f:.3f} +- {ef:.3f} (E_K {EK:.7f} +- {EKerr:.1e} given; E_K - E_P0 = {g:.3e}); prediction 0.8-1.1 (65%), kill f < 0.5')
    else: print('FLIP SHARE: no --EK given (E_K from the K baseline run is not passed to this readout)')


def selftest():
    import tempfile
    rng = np.random.default_rng(2); r = tempfile.mkdtemp()
    for a, mu in (('SN', -0.49890), ('P0', -0.49880)):
        for k in range(4):
            d = f'{r}/out/{a}_{k}'; os.makedirs(d); e = mu + 3e-4 * rng.standard_normal(600); e[100] += 5e-3 * (a == 'P0' and k == 0)
            np.save(d + '/E_mix.npy', e); open(d + '/progress.txt', 'w').write('PROGRESS STOP_REASON: ceiling x\n')
    out = subprocess.run([sys.executable, __file__, r, '--EK', '-0.49900', '--EKerr', '5e-6'], capture_output=True, text=True).stdout; print(out)
    d = [l for l in out.splitlines() if l.startswith('DIFF')][0]; assert abs(float(d.split('=')[1].split()[0]) + 1e-4) < 4e-5, d
    assert 'FLIP SHARE f = ' in out and 'TAIL (max' in out and 'ARM SN' in out; t = [l for l in out.splitlines() if l.startswith('TAIL')][0]; assert float(t.split('P0')[1].split()[0]) > 8, t
    print('SELFTEST OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest()
    else:
        a = sys.argv; EK = float(a[a.index('--EK') + 1]) if '--EK' in a else None; EKe = float(a[a.index('--EKerr') + 1]) if '--EKerr' in a else 0.0; main(a[1], EK, EKe)
