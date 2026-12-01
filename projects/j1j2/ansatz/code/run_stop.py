#!/usr/bin/env python3
"""run_stop.py (2026-12-01): launcher-side wrapper that gives ONE-CHAIN-PER-PROCESS 8x8 FN grades the registered in-run stop (stop_rule.FNStop) without touching grade_hl.py / grade_pp.py / gfmc_aug8.py.
usage: run_stop.py {hl|pp} OUT <the usual grade_hl.py | grade_pp.py arguments> --stop_group DIR1,DIR2,DIR3,DIR4 [--stop_bar 1e-5 --stop_floor 65 --stop_every 5 --stop_confirm 2 --pad_rows 32]
  hl -> grade_hl.main (K, P0, E1, E1n, S1, EJ*, EB*), pp -> grade_pp.main (B1).  OUT must be one of the four --stop_group dirs (the chain's own); the others are the sibling chains' output dirs (shared filesystem).
Rule (stop_rule.FNStop, bar per site on err = max(chain scatter of the 4 chain means, combined blocking error), >= floor post-burn blocks, no drift between halves, confirm consecutive checks every `every` blocks):
  evaluated after every block of THIS chain on the COMMON prefix of the 4 chains (this chain from memory, siblings from their blocks.jsonl): the checks at post-burn floor, floor+every, ... up to the common length are replayed on a fresh FNStop,
  so the decision is a function of the common prefix only (stateless, independent of when a chain happens to look; never reads an energy VALUE except through the error of the traces; a chain whose siblings have not started never stops early).
  On stop: this chain finishes the block it is in, writes its normal outputs (E_mix.npy, blocks.npz, result.json), and logs 'STOP_REASON: bar reached ...' (the MAXSEC line the run loop prints is replaced).  Other endings are logged too:
  'STOP_REASON: ceiling' (all --burn + --blocks blocks done), 'STOP_REASON: maxsec' (wall budget hit first), 'STOP_REASON: abort <status>' (NaN).  stop.json in OUT carries the last decision.  A crash leaves no STOP_REASON line.
--pad_rows N (B1 only): pad every one_swap_ratios call to a multiple of N rows with copies of the last row (outputs sliced back): BareM1Sign does not pad, so every distinct refresh size compiled a new kernel.  Row results must be unchanged (checked in ts_known_cases.py).
The ceiling is the run's own --burn + --blocks; the wall budget is --maxsec (launcher sets it > ceiling x seconds/block with margin)."""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def take(argv, flag, cast, default):
    if flag in argv:
        i = argv.index(flag); v = cast(argv[i + 1]); del argv[i:i + 2]; return v
    return default


argv = sys.argv[1:]
kind = argv.pop(0); assert kind in ('hl', 'pp'), kind
group = take(argv, '--stop_group', str, ''); bar = take(argv, '--stop_bar', float, 1e-5); floor = take(argv, '--stop_floor', int, 65)
every = take(argv, '--stop_every', int, 5); confirm = take(argv, '--stop_confirm', int, 2); pad = take(argv, '--pad_rows', int, 0)
OUT = os.path.abspath(argv[0]); dirs = [os.path.abspath(d) for d in group.split(',') if d]
assert len(dirs) >= 4 and OUT in dirs, f'--stop_group must list the 4 chain dirs including OUT ({OUT}): {dirs}'
sibs = [d for d in dirs if d != OUT]
import grade_hl as H
import gfmc_aug8 as G8
import stop_rule as S
NS = 64
ST = dict(a=None, P=None, orig_maxsec=None, stop=None, last=None, own=[])


def read_chain(d):
    p = os.path.join(d, 'blocks.jsonl'); out = []
    try:
        for l in open(p):
            try: out.append(json.loads(l)['emix'] / NS)
            except (ValueError, KeyError): break                       # partial last line
    except OSError: pass
    return np.array(out, float)


def decide(own, a):
    C = [np.asarray(own, float)] + [read_chain(d) for d in sibs]
    n = min(len(c) for c in C)
    if n < a.burn + floor: return None, n
    rule = S.FNStop(bar, burn=a.burn, floor=floor, ceiling=a.burn + a.blocks, check_every=every, confirm=confirm); r = None; k = a.burn + floor
    while k <= n: r = rule.update([c[:k] for c in C]); k += every
    if k - every != n: r = rule.update([c[:n] for c in C])            # the last common block (not a due check unless it is the ceiling)
    return r, n


class GFMCStop(H.GFMCRec):
    def block(self):
        r = super().block(); a = ST['a']; ST['own'].append(r['emix'] / NS)
        if ST['stop'] is None and len(ST['own']) >= a.burn + floor:
            dec, n = decide(ST['own'], a); ST['last'] = dec
            if dec is not None and len(ST['own']) % every == 0: ST['P'](S.FNStop.line(dec) + f' | own blocks {len(ST["own"])} common {n}')
            if dec is not None and dec['stop_reason'] == 'bar reached':
                ST['stop'] = dec; ST['orig_maxsec'] = a.maxsec; a.maxsec = -1.0                  # the run loop breaks after this block; P() below restores maxsec and logs the reason
        return r


H.GFMCRec = GFMCStop
_rc = G8.run_chain


def run_chain(g, X0, out, a, info, P):
    ST['a'] = a; ST['P'] = P

    def P2(msg):
        if ST['stop'] is not None and str(msg).startswith('MAXSEC reached'):
            a.maxsec = ST['orig_maxsec']; P(S.FNStop.line(ST['stop']) + f' | own blocks {len(ST["own"])}'); return
        P(msg)
    res = _rc(g, X0, out, a, info, P2)
    if ST['stop'] is not None: reason = 'bar reached'
    elif res['status'] != 'OK': reason = 'abort ' + str(res['status'])
    elif res['nblocks'] >= a.burn + a.blocks: reason = 'ceiling'
    else: reason = 'maxsec'
    last = ST['last']; line = (S.FNStop.line(dict(last, stop=True, stop_reason=reason)) if last is not None else f'STOP_REASON: {reason} (no decision: fewer than burn+floor blocks or siblings behind)')
    if reason not in ('bar reached',): P(line.replace('STOP_REASON: ' + str(last['stop_reason']) if last is not None and last['stop_reason'] else 'STOP_REASON: None', 'STOP_REASON: ' + reason, 1))
    json.dump(dict(stop_reason=reason, own_blocks=len(ST['own']), burn=a.burn, ceiling_blocks=a.burn + a.blocks, bar=bar, floor=floor, every=every, confirm=confirm, last=last,
                   group=dirs), open(os.path.join(out, 'stop.json'), 'w'), indent=1, default=float)
    return res


G8.run_chain = run_chain
if pad:
    import pp2_lemma as PL
    _osr = PL.one_swap_ratios

    def padded(params, x, dtype='f64', img_chunk=1, walker_chunk=256, _broken=False, return_logB=False):
        x = np.asarray(x); n = len(x); m = -(-n // pad) * pad
        if m != n: x = np.concatenate([x, np.repeat(x[-1:], m - n, 0)])
        o = _osr(params, x, dtype, img_chunk, walker_chunk, _broken, return_logB)
        return tuple(q[:n] for q in o) if return_logB else o[:n]
    PL.one_swap_ratios = padded
if kind == 'hl':
    sys.argv = ['grade_hl.py'] + argv; H.main()
else:
    import grade_pp as GP
    sys.argv = ['grade_pp.py'] + argv; GP.main()
