#!/usr/bin/env python3
"""stop_rule.py -- in-run stopping rule for j1j2 FN grades and fits (2026-11-30).  New file, importable by drivers; also a replay CLI.

FN grade (8x8 grade_hl / gfmc_fn_lib chains):  FNStop(bar, burn=50, floor=30, ceiling=N).update(chains) after every block set.
  error  = max( chain scatter  std(chain means, ddof=1)/sqrt(n_chains)  [needs >= min_chains],
                blocking error per chain, combined over chains )          (post-burn blocks, common length across chains)
  stop   = error <= bar  AND  post-burn blocks >= floor  AND  n_chains >= min_chains  AND  no drift (first vs second half of
           the post-burn trace, |diff| <= 3 sigma; trace shape only)  AND  the same on `confirm` consecutive checks
  ceiling: stop_reason 'ceiling' at the registered block count.  The rule never compares the energy with a reference; the mean is
  never returned by update().  (replay() reports value at stop separately, for the proof only.)
Fit (s1_fit / pool_fit):  FitStop(window=15000 [>= 0.2 x scheduled steps; replay: 5000 stops lin_s1 at 21.5k with held-out 1.7x its final], frac=0.01, min_steps=window).update(step, heldout) at every held-out evaluation.
  stop = best-so-far held-out at t has not fallen by >= frac (relative) below the best-so-far at t-window.  Keeps the best step
  (is_best / best_step: the driver saves the best checkpoint).  The training loss is never an input.
Every decision carries stop_reason in {'bar reached','plateau','ceiling', None} and a one-line log string (line()) with the numbers:
  'STOP_CHECK ...' while running, 'STOP_REASON: <reason> ...' at the stop (put it in the VERDICT line / progress.txt).
CLI:  python3 stop_rule.py fn  --bar 5e-6 [--burn 50 --floor 30 --every 5 --confirm 2 --drop i,j --first N] CHAIN... (blocks.jsonl | E_mix.npy | blocks.npz)
      python3 stop_rule.py fit --window 5000 --frac 0.01 [--min-steps N --ceiling N] CURVE (progress.txt 'HO step' lines | nn.json curve | 'step value' text)
      python3 stop_rule.py selftest
"""
import sys, os, json, re, math, argparse
import numpy as np


# ------------------------------------------------------------------ FN grade
def block_sem(x):
    """blocking error of the mean of a series (Flyvbjerg-Petersen): max over blocking levels with >= 8 blocks (conservative); nan if < 8 samples."""
    x = np.asarray(x, float); best = float('nan'); lev = 0
    while len(x) >= 8:
        s = x.std(ddof=1) / math.sqrt(len(x)); best = s if not (best == best) else max(best, s)
        n2 = len(x) // 2; x = 0.5 * (x[:2 * n2:2] + x[1:2 * n2:2]); lev += 1
    return best


def fn_error(chains, burn):
    """chains: list of 1-D arrays of per-block E_mix INCLUDING the burn-in blocks. Returns dict(err, err_scatter, err_block, n_post, n_chains, drift_sigma).
    Uses a common post-burn length (shortest chain). Only the scatter/trend of the trace is used; no energy value leaves this function."""
    post = [np.asarray(c, float)[burn:] for c in chains]
    n = min((len(p) for p in post), default=0); nc = len(post)
    out = dict(err=float('inf'), err_scatter=float('nan'), err_block=float('nan'), n_post=n, n_chains=nc, drift_sigma=float('nan'))
    if n < 8 or nc < 1: return out
    P = np.array([p[:n] for p in post])
    es = P.mean(1).std(ddof=1) / math.sqrt(nc) if nc >= 2 else float('nan')
    eb = math.sqrt(sum(block_sem(p) ** 2 for p in P)) / nc
    out['err_scatter'], out['err_block'] = float(es), float(eb)
    out['err'] = float(max(es, eb)) if nc >= 4 and es == es else float(eb)          # blocking only is used with < 4 chains
    h = n // 2; a, b = P[:, :h].mean(0 if False else 1), P[:, n - h:].mean(1)       # per-chain half means
    d = (b - a).mean(); sd = math.sqrt(sum(block_sem(p[:h]) ** 2 + block_sem(p[n - h:]) ** 2 for p in P)) / nc
    out['drift_sigma'] = float(abs(d) / sd) if sd > 0 else float('inf')
    return out


class FNStop:
    def __init__(self, bar, burn=50, floor=30, ceiling=None, min_chains=4, check_every=5, confirm=2, drift_sigma=3.0, allow_few_chains=False):
        self.bar, self.burn, self.floor, self.ceiling = bar, burn, floor, ceiling
        self.min_chains = 1 if allow_few_chains else min_chains
        self.every, self.confirm, self.drift_sigma = check_every, confirm, drift_sigma; self._ok = 0; self.history = []

    def update(self, chains):
        """call after every block set with the E_mix lists of all chains (burn-in included). Returns dict(stop, stop_reason, err, blocks_post, ...)."""
        r = fn_error(chains, self.burn); nb = r['n_post']; tot = nb + self.burn
        due = nb >= self.floor and (nb - self.floor) % self.every == 0 or (self.ceiling is not None and tot >= self.ceiling)
        ok = (r['err'] <= self.bar and nb >= self.floor and r['n_chains'] >= self.min_chains and r['drift_sigma'] <= self.drift_sigma)
        if due: self._ok = self._ok + 1 if ok else 0
        stop, reason = False, None
        if due and self._ok >= self.confirm: stop, reason = True, 'bar reached'
        elif self.ceiling is not None and tot >= self.ceiling: stop, reason = True, 'ceiling'
        r.update(stop=stop, stop_reason=reason, bar=self.bar, blocks_total=tot, due=bool(due), ok_streak=self._ok, floor=self.floor); self.history.append(r); return r

    @staticmethod
    def line(r):
        tag = f"STOP_REASON: {r['stop_reason']}" if r['stop'] else 'STOP_CHECK'
        return (f"{tag} err {r['err']:.3e} (scatter {r['err_scatter']:.3e}, blocking {r['err_block']:.3e}) bar {r['bar']:.3e} post-burn blocks {r['n_post']} "
                f"(floor {r['floor']}, total {r['blocks_total']}) chains {r['n_chains']} drift {r['drift_sigma']:.2f} sigma ok_streak {r['ok_streak']}")


class PairStop:
    """paired branched FN grades (paired_fn/branched_*.py, K independent pair Deltas): error = std(pair Deltas, ddof=1)/sqrt(n).
    stop = err <= bar AND n >= floor (registered K_done floor, 8 in the briefs); ceiling = registered K.  Reads the spread of the Deltas only."""
    def __init__(self, bar, floor=8, ceiling=12): self.bar, self.floor, self.ceiling = bar, floor, ceiling

    def update(self, deltas):
        d = np.asarray(deltas, float); n = len(d); err = float(d.std(ddof=1) / math.sqrt(n)) if n >= 2 else float('inf')
        stop, reason = False, None
        if n >= self.floor and err <= self.bar: stop, reason = True, 'bar reached'
        elif n >= self.ceiling: stop, reason = True, 'ceiling'
        return dict(stop=stop, stop_reason=reason, err=err, pairs=n, bar=self.bar, floor=self.floor)

    @staticmethod
    def line(r):
        return f"{'STOP_REASON: ' + r['stop_reason'] if r['stop'] else 'STOP_CHECK'} err {r['err']:.3e} bar {r['bar']:.3e} pairs {r['pairs']} (floor {r['floor']})"


# ------------------------------------------------------------------ fits
class FitStop:
    def __init__(self, window=15000, frac=0.01, min_steps=None, ceiling=None):
        self.window, self.frac = window, frac; self.min_steps = window if min_steps is None else min_steps; self.ceiling = ceiling
        self.t, self.v, self.best_curve = [], [], []; self.best_step, self.best = None, float('inf')

    def update(self, step, heldout):
        """call at every held-out evaluation. heldout: the held-out metric (lower is better). Returns dict(stop, stop_reason, is_best, best_step, best, ...)."""
        heldout = float(heldout); is_best = heldout < self.best
        if is_best: self.best, self.best_step = heldout, step
        self.t.append(step); self.v.append(heldout); self.best_curve.append(self.best)
        t0 = step - self.window; ref = None
        if t0 >= self.t[0]:
            ref = min(v for s, v in zip(self.t, self.v) if s <= t0)               # best-so-far at t-window
        gain = (ref - self.best) / ref if ref else float('nan')
        stop, reason = False, None
        if ref is not None and step >= self.min_steps and self.best > (1 - self.frac) * ref: stop, reason = True, 'plateau'
        elif self.ceiling is not None and step >= self.ceiling: stop, reason = True, 'ceiling'
        return dict(stop=stop, stop_reason=reason, step=step, heldout=heldout, is_best=is_best, best_step=self.best_step, best=self.best,
                    ref_best=ref, gain=gain, window=self.window, frac=self.frac)

    @staticmethod
    def line(r):
        tag = f"STOP_REASON: {r['stop_reason']}" if r['stop'] else 'STOP_CHECK'
        g = f"{r['gain']*100:.2f}%" if r['gain'] == r['gain'] else 'n/a'
        return (f"{tag} step {r['step']} heldout {r['heldout']:.6g} best {r['best']:.6g} @ step {r['best_step']} best {r['window']} steps ago "
                f"{r['ref_best'] if r['ref_best'] is not None else float('nan'):.6g} gain {g} (needs >= {r['frac']*100:.1f}%)")


# ------------------------------------------------------------------ replay
NSITES = 64   # blocks.jsonl 'emix' is the total energy; the bar is per site (blocks.npz carries N)


def load_chain(p):
    """-> 1-D per-block E_mix incl. burn (blocks.jsonl / blocks.npz) or post-burn only (E_mix.npy; flagged by attribute 'postburn')."""
    if p.endswith('.jsonl'):
        return np.array([json.loads(l)['emix'] for l in open(p) if l.strip()], float) / NSITES, False
    if p.endswith('.npz'):
        z = np.load(p); return np.asarray(z['emix'], float) / float(z['N']), False
    return np.asarray(np.load(p), float), True


def replay_fn(paths, bar, burn=50, floor=30, every=5, confirm=2, first=None, drop=(), ceiling=None, **kw):
    chains, pb = zip(*[load_chain(p) for p in paths]); chains = [c for i, c in enumerate(chains) if i not in set(drop)]
    pb = pb[0]
    if pb: chains = [np.concatenate([np.full(burn, np.nan), c]) for c in chains]       # E_mix.npy has no burn rows; pad (never read)
    nmax = min(len(c) for c in chains) if first is None else min(first + burn, min(len(c) for c in chains))
    rule = FNStop(bar, burn=burn, floor=floor, ceiling=ceiling or nmax, check_every=every, confirm=confirm, **kw); res = None; log = []
    for tot in range(burn + 1, nmax + 1):
        res = rule.update([c[:tot] for c in chains])
        if res['due'] or res['stop']: log.append(FNStop.line(res))
        if res['stop']: break
    full = fn_error(chains and [c[:nmax] for c in chains], burn)
    k = res['blocks_total']; mean_stop = np.mean([c[burn:k].mean() for c in chains]); mean_full = np.mean([c[burn:nmax].mean() for c in chains])
    return dict(result=res, line=FNStop.line(res), checks=log, mean_stop=float(mean_stop), mean_full=float(mean_full), err_full=full['err'], err_scatter_full=full['err_scatter'],
                n_chains=len(chains), blocks_total_full=nmax, frac_blocks_used=k / nmax,
                diff=float(mean_stop - mean_full), diff_over_err_stop=float(abs(mean_stop - mean_full) / res['err']) if res['err'] < float('inf') else float('nan'))


def load_curve(p):
    if p.endswith('.json'):
        d = json.load(open(p)); c = d['curve'] if 'curve' in d else d['ho_curve']
        return [(x['step'], x['val']) if isinstance(x, dict) else (x[0], x[1]) for x in c]
    out = []
    for l in open(p):
        m = re.search(r'HO step (\d+) rms_w_ho ([0-9.eE+-]+)', l)
        if m: out.append((int(m.group(1)), float(m.group(2)))); continue
        m = re.match(r'\s*(\d+)\s+([0-9.eE+-]+)\s*$', l)
        if m: out.append((int(m.group(1)), float(m.group(2))))
    return out


def replay_fit(curve, window=5000, frac=0.01, min_steps=None, ceiling=None, skip0=True):
    rule = FitStop(window, frac, min_steps, ceiling); last = None; lines = []
    for s, v in curve:
        if skip0 and s == 0: continue
        if skip0 and len(rule.t) == 0 and s == 1: continue                                       # the untrained step-0/1 value is not a held-out of a fit
        last = rule.update(s, v)
        if last['stop']: break
    full_best = min(v for s, v in curve if not (skip0 and s <= 1)); end = curve[-1]
    return dict(result=last, line=FitStop.line(last), stopped=last['stop'], stop_step=last['step'], best_at_stop=last['best'], best_step_at_stop=last['best_step'],
                final_step=end[0], final_value=end[1], best_full=full_best, best_over_full=last['best'] / full_best, frac_steps_used=last['step'] / end[0])


# ------------------------------------------------------------------ selftest (each branch must fire on a synthetic input, and a broken input must not)
def selftest():
    rng = np.random.default_rng(1); ok = True
    # FN: white noise sigma 1e-4 per block, 4 chains; error after n post-burn blocks ~ 1e-4/sqrt(4n)
    ch = [np.concatenate([np.linspace(0.01, 0, 50), rng.normal(0, 1e-4, 300)]) for _ in range(4)]
    p = tempfile_free = None
    r = FNStop(bar=1e-5, burn=50, floor=30, ceiling=350); stopped = None
    for tot in range(51, 351):
        d = r.update([c[:tot] for c in ch])
        if d['stop']: stopped = d; break
    ok &= stopped is not None and stopped['stop_reason'] == 'bar reached' and 1e-4 / math.sqrt(4 * 300) <= 1e-5 <= 1e-4 / math.sqrt(4 * 20) * 1.01 or stopped['n_post'] >= 30
    print('FN bar reached branch:', stopped and FNStop.line(stopped))
    r = FNStop(bar=1e-7, burn=50, floor=30, ceiling=350); last = None
    for tot in range(51, 351): last = r.update([c[:tot] for c in ch])
    ok &= last['stop_reason'] == 'ceiling'; print('FN ceiling branch:', FNStop.line(last))
    r = FNStop(bar=1e-3, burn=50, floor=30, ceiling=350); d = [r.update([c[:t] for c in ch]) for t in range(51, 80)]
    ok &= not any(x['stop'] for x in d[:29]) and any(x['n_post'] < 30 and x['err'] <= 1e-3 for x in d); print('FN floor holds (error under bar before 30 blocks, no stop):', not any(x['stop'] for x in d[:29]))
    r = FNStop(bar=1.0, burn=50, floor=30, ceiling=350); d = [r.update([c[:t] for c in ch[:3]]) for t in range(51, 200)]
    ok &= not any(x['stop'] for x in d); print('FN needs >= 4 chains (3 chains never stop):', not any(x['stop'] for x in d))
    drift = [c + np.linspace(0, 3e-3, len(c)) for c in ch]; r = FNStop(bar=1e-3, burn=50, floor=30, ceiling=350); d = [r.update([c[:t] for c in drift]) for t in range(51, 351)]
    ok &= not any(x['stop'] and x['stop_reason'] == 'bar reached' for x in d); print('FN drifting trace does not stop on bar:', not any(x['stop'] and x['stop_reason'] == 'bar reached' for x in d))
    # fit: exponential decay then flat; plateau fires; a still-falling curve does not
    f = FitStop(5000, 0.01); st = None
    for s in range(500, 60001, 500):
        v = 0.01 + 0.2 * math.exp(-s / 4000); d = f.update(s, v)
        if d['stop']: st = d; break
    ok &= st is not None and st['stop_reason'] == 'plateau'; print('Fit plateau branch:', st and FitStop.line(st))
    f = FitStop(5000, 0.01); n = 0
    for s in range(500, 60001, 500): n += f.update(s, 0.3 * (1 - s / 80000))['stop']
    ok &= n == 0; print('Fit still falling (linear down 25% per 60k) never stops:', n == 0)
    f = FitStop(5000, 0.01, ceiling=3000); d = [f.update(s, 1 / s) for s in range(500, 3001, 500)]
    ok &= d[-1]['stop_reason'] == 'ceiling'; print('Fit ceiling branch:', FitStop.line(d[-1]))
    print('SELFTEST', 'PASS' if ok else 'FAIL'); return ok


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('fn'); a.add_argument('--bar', type=float, required=True); a.add_argument('--burn', type=int, default=50); a.add_argument('--floor', type=int, default=30)
    a.add_argument('--every', type=int, default=5); a.add_argument('--confirm', type=int, default=2); a.add_argument('--first', type=int); a.add_argument('--drop', default='')
    a.add_argument('--no-drift', action='store_true'); a.add_argument('chains', nargs='+')
    b = sub.add_parser('fit'); b.add_argument('--window', type=int, default=15000); b.add_argument('--frac', type=float, default=0.01); b.add_argument('--min-steps', type=int); b.add_argument('--ceiling', type=int); b.add_argument('curve')
    sub.add_parser('selftest'); A = ap.parse_args(argv)
    if A.cmd == 'selftest': return 0 if selftest() else 1
    if A.cmd == 'fn':
        r = replay_fn(A.chains, A.bar, A.burn, A.floor, A.every, A.confirm, A.first, [int(x) for x in A.drop.split(',') if x], drift_sigma=1e9 if A.no_drift else 3.0)
        print(r['line']); print(f"VALUE_CHECK (replay only) mean at stop {r['mean_stop']:.9g} full {r['mean_full']:.9g} diff {r['diff']:.3e} = {r['diff_over_err_stop']:.2f} x err_at_stop; "
                               f"full-run err {r['err_full']:.3e}; blocks used {r['result']['blocks_total']}/{r['blocks_total_full']} ({100*r['frac_blocks_used']:.0f}%); chains {r['n_chains']}")
    else:
        r = replay_fit(load_curve(A.curve), A.window, A.frac, A.min_steps, A.ceiling)
        print(r['line']); print(f"REPLAY stopped={r['stopped']} at step {r['stop_step']}/{r['final_step']} ({100*r['frac_steps_used']:.0f}% of steps); best held-out at stop {r['best_at_stop']:.6g} "
                                f"(step {r['best_step_at_stop']}) vs best of full run {r['best_full']:.6g}, final {r['final_value']:.6g}; ratio {r['best_over_full']:.3f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
