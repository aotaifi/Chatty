#!/usr/bin/env python3
"""pair_analyze.py RUNDIR [--selftest]: readout and gate of the 8x8 K-vs-F pair (FN-lead design 2026-12-02; ANALYSIS_BRIEF.md in RUNDIR).
RUNDIR/out/{K,F}_k/{E_mix.npy (post-burn blocks, per site), blocks.jsonl, run_info.json, progress.txt}, k = 0..3.
Arm value = mean of the 4 chain means, error = chain scatter std(ddof=1)/sqrt(4) (3 dof).  D = E_K - E_F, sigma_D = hypot(scatters).
Verdict (FN-lead): PASS  D <= -3e-5 at >= 3 sigma_D;  KILL  D > -2e-5;  else NOT RESOLVED (no rerun without a reason from the raw curves).
TAIL GATE on F (and printed for K): per chain, max over post-burn blocks of |E_block - median| / MAD, MAD = median |E_block - median| (raw, not x1.4826: K stage 1 read max 4.4 MAD, E1 spikes 7-28 MAD);
  F passes if the maximum over its 4 chains is <= 7.  If F fails: 'PAIR SAYS NOTHING (F tail)': no verdict, the means are printed as diagnostic only.
Reproducibility line: K fresh vs stage-1 K -0.4989382(83) (r8x8_stage1/K_theorie/r2).  Exit 0 always except missing data (exit 2): the text is the gate."""
import sys, os, json, glob, subprocess
import numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
K_STAGE1 = (-0.4989382, 8.3e-6); BAR_PASS, BAR_KILL, NSIG, MADMAX = -3e-5, -2e-5, 3.0, 7.0


def mad_max(e):
    e = np.asarray(e, float); m = np.median(e); mad = np.median(np.abs(e - m))
    return float(np.max(np.abs(e - m)) / mad) if mad > 0 else float('inf')


def load(rundir, arm):
    ch = []
    for d in sorted(glob.glob(f'{rundir}/out/{arm}_[0-9]')):
        if not os.path.exists(d + '/E_mix.npy'): continue
        ch.append(np.load(d + '/E_mix.npy'))
    return ch


def arm_value(ch):
    m = np.array([c.mean() for c in ch]); n = len(m)
    return dict(n=n, mean=float(m.mean()), err=float(np.std(m, ddof=1) / np.sqrt(n)) if n > 1 else float('nan'), means=m.tolist(), blocks=[len(c) for c in ch], mad=[mad_max(c) for c in ch])


def stop_reasons(rundir, arm):
    out = []
    for d in sorted(glob.glob(f'{rundir}/out/{arm}_[0-9]')):
        try: ls = [l for l in open(d + '/progress.txt') if 'STOP_REASON' in l]
        except OSError: ls = []
        out.append(' '.join(ls[-1].split('STOP_REASON:')[1].split()[:3]) if ls else '?')
    return out


def verdict(K, F):
    d = K['mean'] - F['mean']; s = float(np.hypot(K['err'], F['err'])); z = d / s
    tail = max(F['mad']) > MADMAX
    if tail: v = 'PAIR SAYS NOTHING (F has a tail: max block %.1f MAD > %.0f)' % (max(F['mad']), MADMAX)
    elif d <= BAR_PASS and z <= -NSIG: v = 'PASS (E_K - E_F <= -3e-5 at >= 3 sigma)'
    elif d > BAR_KILL: v = 'KILL (E_K - E_F > -2e-5)'
    else: v = 'NOT RESOLVED (between the lines; no rerun without a reason from the raw curves)'
    return d, s, z, v, tail


def main(rundir):
    K = load(rundir, 'K'); F = load(rundir, 'F')
    if len(K) < 2 or len(F) < 2: print(f'NO DATA: K chains {len(K)}, F chains {len(F)} in {rundir}/out'); sys.exit(2)
    vk, vf = arm_value(K), arm_value(F)
    for nm, v in (('K (fresh seeds)', vk), ('F (delta 0.1)', vf)):
        print(f'ARM {nm}: E/site = {v["mean"]:.7f} +- {v["err"]:.1e} (chain scatter, {v["n"]} chains, post-burn blocks {v["blocks"]}); chain means ' + ' '.join(f'{x:.7f}' for x in v['means']))
    for arm in ('K', 'F'):
        fs = []
        for i, c in enumerate(load(rundir, arm)): f = f'{rundir}/_series_{arm}_{i}.npy'; np.save(f, c); fs.append(f)
        q = subprocess.run(['python3', '/project/theorie/a/A.Otaifi/tools/quotable.py', 'series'] + fs + ['--name', f'E_mix/site {arm} (8x8 pair)'], capture_output=True, text=True)
        print(f'  quotable.py {arm}: ' + (q.stdout.strip().splitlines() or ['(no output) ' + q.stderr[-200:]])[0]); print(f'  STOP_REASON {arm}: ' + '; '.join(stop_reasons(rundir, arm)))
    print('TAIL (max |block - median|/MAD per chain): K ' + ' '.join(f'{x:.1f}' for x in vk['mad']) + ' | F ' + ' '.join(f'{x:.1f}' for x in vf['mad']) + f' | bar {MADMAX:.0f} on F: ' + ('PASS' if max(vf['mad']) <= MADMAX else 'FAIL') + (' (K: ' + ('<= 7' if max(vk['mad']) <= MADMAX else '> 7 K ALSO HAS A TAIL') + ')'))
    d, s, z, v, tail = verdict(vk, vf)
    rs = float(np.hypot(vk['err'], K_STAGE1[1])); rd = vk['mean'] - K_STAGE1[0]
    print(f'REPRO: K fresh - K stage 1 (-0.4989382(83)) = {rd:+.2e}, sigma_combined {rs:.1e} ({rd / rs:+.2f} sigma)')
    if tail: print(f'DIAGNOSTIC ONLY (F has a tail, the pair says nothing): E_K - E_F = {d:.3e} +- {s:.1e} ({z:+.1f} sigma)')
    else: print(f'PAIR: E_K - E_F = {d:.3e} +- {s:.1e} per site ({z:+.1f} sigma); prediction -6(2)e-5 (FN-lead 65%)')
    print('VERDICT_PAIR ' + v)


def selftest():
    rng = np.random.default_rng(1); import tempfile
    def mk(root, kmean, fmean, ftail=False):
        for arm, mu in (('K', kmean), ('F', fmean)):
            for k in range(4):
                d = f'{root}/out/{arm}_{k}'; os.makedirs(d); e = mu + 1e-4 * rng.standard_normal(200) + 3e-6 * k
                if ftail and arm == 'F' and k == 0: e[50] += 1e-2
                np.save(d + '/E_mix.npy', e); open(d + '/progress.txt', 'w').write('PROGRESS STOP_REASON: bar reached err 9e-06 x\n')
    for name, km, fm, ft, exp in (('pass', -0.49890, -0.49883, False, 'PASS'), ('kill', -0.49884, -0.49883, False, 'KILL'), ('between', -0.498855, -0.49883, False, 'NOT RESOLVED'), ('tail', -0.49890, -0.49883, True, 'PAIR SAYS NOTHING')):
        r = tempfile.mkdtemp(); mk(r, km, fm, ft); out = subprocess.run([sys.executable, __file__, r], capture_output=True, text=True).stdout
        line = [l for l in out.splitlines() if l.startswith('VERDICT_PAIR')][0]; print(name, '->', line); assert exp in line, (name, out)
    print('SELFTEST OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest()
    else: main(sys.argv[1])
