#!/usr/bin/env python3
"""k5_stop.py GDIR_A GDIR_B STOPFILE [--minblocks 260] [--own 0.8e-5]: one look of the K5 stop rule (ws8_stopdiff style).  Arm A = GDIR_A/ST_* (K5), arm B = GDIR_B/ST_* (K4 reference); complete chains only (>= minblocks post-burn blocks, burn 30), >= 2 per arm, quotable rc 0 per arm.
D = (E_A - E_B)/|K_FN| unpaired (quotable.run_diff).  STOP (writes STOPFILE) when |D| > 3 sigma_D (either sign) or the chain-mean error of arm A, std(chain means)/sqrt(n)/|K|, <= --own (K4's 0.8e-5 relative)."""
import os, sys, json, glob, argparse
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import numpy as np, quotable as Q
ap = argparse.ArgumentParser(); ap.add_argument('ga'); ap.add_argument('gb'); ap.add_argument('stop'); ap.add_argument('--minblocks', type=int, default=260); ap.add_argument('--burn', type=int, default=30); ap.add_argument('--nsig', type=float, default=3.0)
ap.add_argument('--own', type=float, default=0.8e-5); ap.add_argument('--noown', action='store_true'); ap.add_argument('--tag', default='k5'); a = ap.parse_args(); K = -0.4989409
def arm(g):
    ser, names = [], []
    for d in sorted(glob.glob(os.path.join(g, 'ST_*')), key=lambda s: int(s.rsplit('_', 1)[1])):
        p = os.path.join(d, 'blocks.jsonl')
        if not os.path.exists(p): continue
        try: v = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]
        except Exception: continue
        if len(v) - a.burn >= a.minblocks: ser.append(np.array(v[a.burn:a.burn + a.minblocks])); names.append(d.rstrip('/') + '/E_mix')
    return ser, names
A, na = arm(a.ga); B, nb = arm(a.gb); msg = f'{__import__("time").strftime("%F %T")} complete chains A {len(A)} B {len(B)}'; stop = False
if len(A) >= 2 and len(B) >= 2:
    rca, _ = Q.check_series('A', A, names=na); rcb, _ = Q.check_series('B', B, names=nb)
    ns = argparse.Namespace(a=na, b=nb, paired=False, burn=0, plot=None, name='D', chain_p=None); val, err, fails, info = Q.run_diff(ns, A, B); rel = val / abs(K); er = err / abs(K)
    m = np.array([x.mean() for x in A]); own = m.std(ddof=1) / np.sqrt(len(m)) / abs(K)
    msg += f' | quotable A rc {rca} B rc {rcb} | D {rel:.4e} +- {er:.2e} ({abs(rel) / er:.1f} sigma) fails {len(fails)} | K5 own error {own:.2e}'
    if rca == 0 and rcb == 0 and not fails and (abs(rel) > a.nsig * er or (own <= a.own and not a.noown)): stop = True; msg += ' STOP ' + ('separated' if abs(rel) > a.nsig * er else 'own error')
open(os.path.join(a.ga, f'stop_{a.tag}.txt'), 'a').write(msg + '\n'); print(msg)
if stop: open(a.stop, 'w').write(msg + '\n')
