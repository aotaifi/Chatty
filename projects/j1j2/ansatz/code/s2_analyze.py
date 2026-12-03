#!/usr/bin/env python3
"""s2_analyze.py ROOT [--selftest]: readout and gate of the ROUND-2 GATE FROM M1 (STORAGE_PROBLEM.md 'EXPERIMENT 1, ROUND-2 GATE FROM M1 (BASE-INPUT CLASS): REGISTERED').
ROOT/<ARM>/out/<ARM>_k/{E_mix.npy, progress.txt}, ARM in PSI1, PSI2, k = 0..7 (8 chain PAIRS: chain k of both arms has the same seed and the same X0; two-swap f64, fixed length).
Per arm (as exp1_analyze / Kbase_analyze.errors): E/site +- err_done = max(err95, err_scatter), err95 = err_tau sqrt(1 + 1.645 d) tail-aware; quotable.py series verdict; TAIL MAD per chain (reference 23).
Difference (registered gain) = E(PSI1) - E(PSI2), positive when psi_2 is lower.  Two errors, both printed, the larger is the gate's:
  unpaired: sqrt(err_done_1^2 + err_done_2^2);  paired: Kbase_analyze.errors on the 8 block-difference series D_k[t] = E1_k[t] - E2_k[t] (same block index; err95 and the scatter of the 8 pair means, 7 dof), and the block correlation rho of the pairs.
GATE (FN-lead): PASS = gain > 3 sigma_diff; KILL = resolved gain < 1e-5 (needs sigma_diff <= 1e-5, else UNRESOLVED); otherwise BETWEEN (lead).  Registered prediction: central 0.5e-4 (0.1-1.0e-4) [conj 45%]."""
import sys, os, glob, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import Kbase_analyze as KA
ARMS = ('PSI1', 'PSI2'); T_PASS, KILL_GAIN, SIG_BAR = 3.0, 1e-5, 1e-5


def load(root, arm):
    return [np.load(d + '/E_mix.npy') for d in sorted(glob.glob(f'{root}/{arm}/out/{arm}_[0-9]')) if os.path.exists(d + '/E_mix.npy')]


def stop_reasons(root, arm):
    r = []
    for d in sorted(glob.glob(f'{root}/{arm}/out/{arm}_[0-9]')):
        try: ls = [l for l in open(d + '/progress.txt') if 'STOP_REASON' in l]
        except OSError: ls = []
        r.append(' '.join(ls[-1].split('STOP_REASON:')[1].split()[:2]) if ls else '?')
    return r


def decide(gain, sig):
    if gain > T_PASS * sig: return 'PASS'
    if sig > SIG_BAR: return 'UNRESOLVED'
    return 'KILL' if gain < KILL_GAIN else 'BETWEEN'


def report(root):
    R = {}; C = {}
    for arm in ARMS:
        ch = load(root, arm)
        if len(ch) < 2: print(f'NO DATA: arm {arm}: {len(ch)} chains under {root}/{arm}/out'); sys.exit(2)
        C[arm] = ch; r = KA.errors(ch); R[arm] = r; fs = []
        for i, c in enumerate(ch): f = f'{root}/_series_{arm}_{i}.npy'; np.save(f, c); fs.append(f)
        qq = subprocess.run(['python3', '/project/theorie/a/A.Otaifi/tools/quotable.py', 'series'] + fs + ['--name', f'E_mix/site {arm} (8x8 round 2, two-swap, {len(ch)} chains)'], capture_output=True, text=True)
        qv = (qq.stdout.strip().splitlines() or ['(no output) ' + qq.stderr[-200:]])[0]
        print(f'GATE {arm}: E/site = {r["mean"]:.7f} +- {r["err_done"]:.1e}  ({r["n"]} chains, post-burn blocks {r["blocks"]}, N = {r["N"]}); sd/block {r["sd"]:.2e}, tau {r["tau"]:.2f}, kurtosis {r["kurt"]:.0f}; err_tau {r["err_tau"]:.2e}, d {r["d"]:.2f}, err95 (tail-aware) {r["err95"]:.2e}, err_scatter {r["err_scatter"]:.2e}')
        print(f'  quotable.py: {qv}'); print('  TAIL MAD (max |block - median|/MAD per chain): ' + ' '.join(f'{x:.1f}' for x in r['mad']) + ' | reference 23: ' + ('none beyond' if max(r['mad']) <= KA.TAIL_REF else 'BEYOND 23 MAD (max %.1f)' % max(r['mad'])) + ' | STOP_REASON ' + '; '.join(stop_reasons(root, arm)))
    n = min(len(C['PSI1']), len(C['PSI2'])); nb = min(min(len(c) for c in C['PSI1'][:n]), min(len(c) for c in C['PSI2'][:n]))
    D = [C['PSI1'][k][:nb] - C['PSI2'][k][:nb] for k in range(n)]; rp = KA.errors(D)
    rho = float(np.mean([np.corrcoef(C['PSI1'][k][:nb], C['PSI2'][k][:nb])[0, 1] for k in range(n)]))
    gain = R['PSI1']['mean'] - R['PSI2']['mean']; s_un = float(np.hypot(R['PSI1']['err_done'], R['PSI2']['err_done'])); s_pa = rp['err_done']; sig = max(s_un, s_pa)
    print(f'GATE_DIFF: E(PSI1) - E(PSI2) = {gain:+.3e} per site (psi_2 lower if positive); {n} pairs x {nb} common blocks; block correlation of the pairs rho = {rho:+.2f}')
    print(f'GATE_DIFF: sigma_diff unpaired (tail-aware, quadrature of the arms) {s_un:.2e}; paired (err_done of the block differences: err95 {rp["err95"]:.2e}, pair scatter {rp["err_scatter"]:.2e}, tail MAD {max(rp["mad"]):.1f}) {s_pa:.2e}; gate uses the larger {sig:.2e} (bar {SIG_BAR:.0e})')
    v = decide(gain, sig)
    print(f'GATE_DIFF: gain/sigma = {gain / sig:+.1f}; registered prediction central 0.5e-4 (0.1-1.0e-4) [conj 45%]; PASS > {T_PASS:.0f} sigma, KILL < {KILL_GAIN:.0e} resolved')
    print(f'VERDICT_EXP1_R2 {v} gain = {gain:+.3e} +- {sig:.1e} ({gain / sig:+.1f} sigma); E1 {R["PSI1"]["mean"]:.7f}, E2 {R["PSI2"]["mean"]:.7f}')
    return v


def selftest():
    import tempfile
    rng = np.random.default_rng(5)
    def mk(root, gain, sd=2.85e-4, n=236, rho=0.0):
        for k in range(8):
            common = rng.standard_normal(n)
            for arm, g in (('PSI1', 0.0), ('PSI2', gain)):
                d = f'{root}/{arm}/out/{arm}_{k}'; os.makedirs(d); np.save(d + '/E_mix.npy', -0.4988 - g + sd * (np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n))); open(d + '/progress.txt', 'w').write('STOP_REASON: ceiling x\n')
    for name, gain, exp in (('gain 5e-5 -> PASS', 5e-5, 'PASS'), ('gain 0 -> KILL', 0.0, 'KILL'), ('gain 1.5e-5 -> not PASS, not KILL (BETWEEN/UNRESOLVED)', 1.5e-5, ('BETWEEN', 'UNRESOLVED'))):
        r = tempfile.mkdtemp(); mk(r, gain); out = subprocess.run([sys.executable, __file__, r], capture_output=True, text=True).stdout
        line = [l for l in out.splitlines() if l.startswith('VERDICT_EXP1_R2')]; print(name, '->', line[0][:100] if line else out[-300:]); assert line and any(e in line[0] for e in ((exp,) if isinstance(exp, str) else exp)), (name, out)
    r = tempfile.mkdtemp(); mk(r, -5e-5); out = subprocess.run([sys.executable, __file__, r], capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.startswith('VERDICT_EXP1_R2')][0]; print('BROKEN (psi_2 5e-5 HIGHER than psi_1) ->', line[:100]); assert 'PASS' not in line
    print('SELFTEST OK')


if __name__ == '__main__':
    selftest() if '--selftest' in sys.argv else report(sys.argv[1])
