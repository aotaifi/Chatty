"""r10_pilot_gate.py RUN [--chains P0_0,P0_1,P0_2,P0_3]: read-out of the 10x10 P0 pilot (gradeL.py chains RUN/out/<chain>).
Per chain (post-burn blocks, blocks.jsonl + blocks.npz burn): s/block (median, after the first two blocks of the run, which carry compiles), sd per block of E_mix/N,
tau_int of E_mix/N (FFT autocorrelation, window c = 5, as tail_exponent.iat), Hill index of the block maxima of the walker local energy above the block median
(el_max - el_med per block, per site; Hill estimator at k = 5..30 over the pooled chains, median over k, as tail_exponent.hill on 'max_up'), and the same for the
lower tail.  Also the known case 2 re-run on walker configurations (RUN/out/known_w/known.json) if present.  Writes RUN/pilot_summary.json.
Last line: R10_PILOT DONE (numbers only; the error verdict is the quotable.py GATE line) | R10_PILOT INCOMPLETE <why>."""
import json, os, sys
import numpy as np
R = sys.argv[1]; chains = (sys.argv[sys.argv.index('--chains') + 1].split(',') if '--chains' in sys.argv else [f'P0_{j}' for j in range(4)])
KS = np.arange(5, 31)


def hill(x, ks=KS):
    x = np.sort(x[x > 0])[::-1]; out = []
    for k in ks:
        out.append(np.nan if k + 1 > len(x) else 1.0 / (np.mean(np.log(x[:k])) - np.log(x[k])))
    return np.array(out)


def iat(x, c=5.0):
    x = x - x.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]; tau = np.cumsum(ac) - 0.5
    for m in range(1, n):
        if m >= c * tau[m]: return max(tau[m], 0.5)
    return max(tau[-1], 0.5)


out = dict(chains={}); why = []; up = []; lo = []
for c in chains:
    d = os.path.join(R, 'out', c); f = os.path.join(d, 'blocks.jsonl')
    if not os.path.exists(f): why.append(f'no {c}'); continue
    rows = [json.loads(l) for l in open(f)]; burn = int(np.load(os.path.join(d, 'blocks.npz'))['burn']); N = json.load(open(os.path.join(d, 'run_info.json')))['N']
    sec = np.array([r['sec'] for r in rows]); post = rows[burn:]
    em = np.array([r['emix'] for r in post]) / N
    if len(em) < 10: why.append(f'{c}: {len(em)} post-burn blocks'); continue
    up.append(np.array([r['el_max'] - r['el_med'] for r in post])); lo.append(np.array([r['el_med'] - r['el_min'] for r in post]))
    out['chains'][c] = dict(blocks_total=len(rows), burn=burn, post=len(em), s_per_block_median=float(np.median(sec[2:])), s_per_block_max=float(sec[2:].max()),
                            sd_block_site=float(em.std(ddof=1)), tau_int_blocks=float(iat(em)), mean_site=float(em.mean()), ess_med=float(np.median([r['ess'] for r in post])))
    print(f'{c}: post-burn blocks {len(em)} (burn {burn}) s/block {np.median(sec[2:]):.2f} sd/block {em.std(ddof=1):.3e} tau {iat(em):.2f}')
if up:
    hu = hill(np.concatenate(up)); hl = hill(np.concatenate(lo))
    out['hill_block_max_up'] = dict(median_k5_30=float(np.nanmedian(hu)), min=float(np.nanmin(hu)), max=float(np.nanmax(hu)), n=int(sum(len(u) for u in up)))
    out['hill_block_max_lo'] = dict(median_k5_30=float(np.nanmedian(hl)), min=float(np.nanmin(hl)), max=float(np.nanmax(hl)))
    sd = [v['sd_block_site'] for v in out['chains'].values()]; tau = [v['tau_int_blocks'] for v in out['chains'].values()]; sp = [v['s_per_block_median'] for v in out['chains'].values()]
    out['pooled'] = dict(sd_block_site_rms=float(np.sqrt(np.mean(np.square(sd)))), tau_mean=float(np.mean(tau)), s_per_block_median=float(np.median(sp)))
    print(f"pooled: s/block {out['pooled']['s_per_block_median']:.2f}  sd/block {out['pooled']['sd_block_site_rms']:.3e}  tau {out['pooled']['tau_mean']:.2f}  "
          f"Hill(block max, upper) {out['hill_block_max_up']['median_k5_30']:.2f} [{out['hill_block_max_up']['min']:.2f}, {out['hill_block_max_up']['max']:.2f}]  lower {out['hill_block_max_lo']['median_k5_30']:.2f}")
kj = os.path.join(R, 'out', 'known_w', 'known.json')
if os.path.exists(kj):
    k = json.load(open(kj)); v = k.get('case2_L10_EL', {}); out['case2_walkers'] = v
    print(('PASS ' if v.get('pass_') else 'FAIL ') + 'case2_L10_EL on walker configs ' + ' '.join(f'{a}={b}' for a, b in v.items() if a != 'pass_'))
else: why.append('no known_w/known.json (case 2 on walkers)')
json.dump(out, open(os.path.join(R, 'pilot_summary.json'), 'w'), indent=1)
print('R10_PILOT ' + ('DONE' if not why else 'INCOMPLETE ' + '; '.join(why)))
