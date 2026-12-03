#!/usr/bin/env python3
"""exp1_analyze.py ROOT [--selftest]: readout and gate of EXPERIMENT 1 ROUND 1 (STORAGE_PROBLEM.md 'EXPERIMENT 1 ROUND-1 GATE: REGISTERED').
ROOT/<ARM>/out/<ARM>_k/{E_mix.npy, progress.txt}, ARM in P0, E1, C0, K, k = 0..3 (4 chains per arm, post-burn blocks, E per site).
Per arm: mean of the 4 chain means; err_done = max(err95, err_scatter) as Kbase_analyze.errors (err95 = tail-aware 95% upper: blocking error x sqrt(1 + 1.645 d), d = bootstrap relative sd of the block variance; err_scatter = sd of the 4 chain means / 2, 3 dof);
quotable.py series verdict per arm; tail = max |block - median|/MAD per chain (reference K fresh 23 MAD); STOP_REASON per chain.
Kept share (registered):  q = (E_P0 - E_C0)/(E_P0 - E_E1) = 1 - (E_C0 - E_E1)/G, G = E_P0 - E_E1;  sigma_q by the delta method on the three arm errors (independent arms; P0 enters G and the numerator).
Gate (FN-lead): q >= 0.5 GO (rounds 2-3); q < 0.3 STOP (fix the copy); in between LEARNING CURVE TO FN-LEAD.  A verdict is read on q; if q +- sigma_q straddles a line it is printed ('straddles').
Control K[S] is read too (E_K, G_K = E_P0 - E_K, and E_K - E_E1); it enters no gate."""
import sys, os, glob, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import Kbase_analyze as KA
ARMS = ('P0', 'E1', 'C0', 'K')


def load(root, arm):
    out = []
    for d in sorted(glob.glob(f'{root}/{arm}/out/{arm}_[0-9]')):
        if os.path.exists(d + '/E_mix.npy'): out.append(np.load(d + '/E_mix.npy'))
    return out


def stop_reasons(root, arm):
    r = []
    for d in sorted(glob.glob(f'{root}/{arm}/out/{arm}_[0-9]')):
        try: ls = [l for l in open(d + '/progress.txt') if 'STOP_REASON' in l]
        except OSError: ls = []
        r.append(' '.join(ls[-1].split('STOP_REASON:')[1].split()[:2]) if ls else '?')
    return r


def qerr(P, E, C):
    """P, E, C = (mean, err). returns q, sigma_q (delta method), G, sigma_G."""
    G = P[0] - E[0]; q = 1 - (C[0] - E[0]) / G
    gC = -1 / G; gE = (P[0] - C[0]) / G ** 2; gP = (C[0] - E[0]) / G ** 2
    return float(q), float(np.sqrt((gC * C[1]) ** 2 + (gE * E[1]) ** 2 + (gP * P[1]) ** 2)), float(G), float(np.hypot(P[1], E[1]))


def verdict(q, s):
    v = 'GO' if q >= 0.5 else ('STOP' if q < 0.3 else 'LEARNING CURVE TO FN-LEAD')
    lines = [x for x in (0.3, 0.5) if abs(q - x) < s]
    return v, ('straddles ' + ' and '.join(f'{x}' for x in lines)) if lines else 'clear of 0.3 and 0.5 at 1 sigma'


def report(root):
    R = {}
    for arm in ARMS:
        ch = load(root, arm)
        if len(ch) < 4: print(f'NO DATA: arm {arm}: {len(ch)} chains with E_mix.npy under {root}/{arm}/out (need 4)'); sys.exit(2)
        r = KA.errors(ch); R[arm] = r
        fs = []
        for i, c in enumerate(ch): f = f'{root}/_series_{arm}_{i}.npy'; np.save(f, c); fs.append(f)
        qq = subprocess.run(['python3', '/project/theorie/a/A.Otaifi/tools/quotable.py', 'series'] + fs + ['--name', f'E_mix/site {arm}[S] (8x8, two-swap, 4 chains)'], capture_output=True, text=True)
        qv = (qq.stdout.strip().splitlines() or ['(no output) ' + qq.stderr[-200:]])[0]
        print(f'GATE {arm}[S]: E/site = {r["mean"]:.7f} +- {r["err_done"]:.1e}  ({r["n"]} chains, post-burn blocks {r["blocks"]}, N = {r["N"]}); err_scatter {r["err_scatter"]:.2e} (3 dof, x t_3 3.18 = {3.18 * r["err_scatter"]:.2e}), err_tau {r["err_tau"]:.2e}, d {r["d"]:.2f}, err95 (tail-aware) {r["err95"]:.2e}')
        print(f'  quotable.py: {qv}'); print('  chain means ' + ' '.join(f'{x:.7f}' for x in r['means']) + ' | STOP_REASON ' + '; '.join(stop_reasons(root, arm)))
        print(f'  TAIL MAD (max |block - median|/MAD per chain): ' + ' '.join(f'{x:.1f}' for x in r['mad']) + f' | reference K fresh 23: ' + ('none beyond' if max(r['mad']) <= KA.TAIL_REF else 'BEYOND 23 MAD (max %.1f)' % max(r['mad'])))
    P = (R['P0']['mean'], R['P0']['err_done']); E = (R['E1']['mean'], R['E1']['err_done']); C = (R['C0']['mean'], R['C0']['err_done']); K = (R['K']['mean'], R['K']['err_done'])
    q, sq, G, sG = qerr(P, E, C); v, why = verdict(q, sq)
    print(f'GATE_Q: G = E_P0 - E_E1 = {G:.3e} +- {sG:.1e} ({G / sG:.1f} sigma); E_C0 - E_E1 = {C[0] - E[0]:+.3e} +- {np.hypot(C[1], E[1]):.1e}')
    print(f'GATE_Q: q = (E_P0 - E_C0)/(E_P0 - E_E1) = {q:.3f} +- {sq:.3f}  (registered prediction 0.5 (0.3-0.7); S1 at M1 1.03(25), B1 0.29(13)); {why}')
    print(f'CONTROL K[S]: E_K = {K[0]:.7f} +- {K[1]:.1e}; G_K = E_P0 - E_K = {P[0] - K[0]:.3e} +- {np.hypot(P[1], K[1]):.1e}; E_K - E_E1 = {K[0] - E[0]:+.3e} +- {np.hypot(K[1], E[1]):.1e}')
    flags = [f'{a}: err_done {R[a]["err_done"]:.1e}' for a in ARMS]
    print('VERDICT_EXP1_R1 ' + {'GO': 'GO', 'STOP': 'STOP', 'LEARNING CURVE TO FN-LEAD': 'LEARNING_CURVE'}[v] + f' q = {q:.3f} +- {sq:.3f} ({why}); errors: ' + '; '.join(flags))
    return dict(q=q, sq=sq, v=v)


def selftest():
    import tempfile
    rng = np.random.default_rng(3)
    def mk(root, gains, sd=1.5e-4, n=125):
        for arm, g in gains.items():
            for k in range(4):
                d = f'{root}/{arm}/out/{arm}_{k}'; os.makedirs(d); np.save(d + '/E_mix.npy', -0.4985 - g + sd * rng.standard_normal(n)); open(d + '/progress.txt', 'w').write('STOP_REASON: ceiling x\n')
    for name, gains, exp in (('q=0.9 -> GO', dict(P0=0, E1=1.5e-4, C0=1.35e-4, K=2e-4), 'GO'), ('q=0.1 -> STOP', dict(P0=0, E1=1.5e-4, C0=0.15e-4, K=2e-4), 'STOP'), ('q=0.4 -> LEARNING', dict(P0=0, E1=1.5e-4, C0=0.6e-4, K=2e-4), 'LEARNING_CURVE')):
        r = tempfile.mkdtemp(); mk(r, gains); out = subprocess.run([sys.executable, __file__, r], capture_output=True, text=True).stdout
        line = [l for l in out.splitlines() if l.startswith('VERDICT_EXP1_R1')]; print(name, '->', line[0][:90] if line else out[-300:]); assert line and exp in line[0], (name, out)
    # BROKEN: swapped roles (C0 data in the E1 slot) must change the verdict
    r = tempfile.mkdtemp(); mk(r, dict(P0=0, E1=0.15e-4, C0=1.5e-4, K=2e-4)); out = subprocess.run([sys.executable, __file__, r], capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.startswith('VERDICT_EXP1_R1')][0]; print('broken (E1 gain smaller than the copy gain: q > 1) ->', line[:90]); assert 'GO' in line
    print('SELFTEST OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest()
    else: report(sys.argv[1])
