#!/usr/bin/env python3
"""ws8_stopdiff.py GDIR_A GDIR_B STOPFILE [--minblocks 260] [--line3 3.0] [--floor 2e-5] [--maxhours H] [--tag NAME]: in-run stop of a FN-difference grade.  Arm A = GDIR_A/ST_*, arm B = GDIR_B/ST_* (E_mix per block /64 from blocks.jsonl,
COMPLETE chains only: >= minblocks post-burn blocks, burn 30).  Every 120 s: both arms need >= 2 complete chains and quotable (check_series rc 0 per arm); D = (E_A - E_B)/|K_FN| unpaired (quotable.run_diff);
STOP (touch STOPFILE) when |D| > 3 sigma_D (either sign) or sigma_D <= 2e-5 (S3 floor).  Writes GDIR_A/stopdiff_<tag>.txt each look.  Exits when STOPFILE exists or after --maxhours."""
import os, sys, json, time, glob, argparse
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import numpy as np, quotable as Q
ap = argparse.ArgumentParser(); ap.add_argument('ga'); ap.add_argument('gb'); ap.add_argument('stop'); ap.add_argument('--minblocks', type=int, default=260); ap.add_argument('--burn', type=int, default=30)
ap.add_argument('--nsig', type=float, default=3.0); ap.add_argument('--floor', type=float, default=2e-5); ap.add_argument('--maxhours', type=float, default=12); ap.add_argument('--tag', default='diff'); ap.add_argument('--once', action='store_true'); ap.add_argument('--minchains', type=int, default=2); a = ap.parse_args()
K = -0.4989409; t0 = time.time(); os.makedirs(a.ga, exist_ok=True)


def arm(g):
    ser, names = [], []
    for d in sorted(glob.glob(os.path.join(g, 'ST_*')), key=lambda s: int(s.rsplit('_', 1)[1])):
        p = os.path.join(d, 'blocks.jsonl')
        if not os.path.exists(p): continue
        try: v = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]
        except Exception: continue
        if len(v) - a.burn >= a.minblocks: ser.append(np.array(v[a.burn:a.burn + a.minblocks])); names.append(d.rstrip('/') + '/E_mix')
    return ser, names


while True:
    A, na = arm(a.ga); B, nb = arm(a.gb); msg = f'{time.strftime("%F %T")} complete chains A {len(A)} B {len(B)}'; stop = False
    if len(A) >= a.minchains and len(B) >= a.minchains:
        try:
            rca, _ = Q.check_series('A', A, names=na); rcb, _ = Q.check_series('B', B, names=nb)
            ns = argparse.Namespace(a=na, b=nb, paired=False, burn=0, plot=None, name='D', chain_p=None)
            val, err, fails, info = Q.run_diff(ns, A, B); rel = val / abs(K); er = err / abs(K)
            msg += f' | quotable A rc {rca} B rc {rcb} | D {rel:.4e} +- {er:.2e} ({abs(rel) / er:.1f} sigma) fails {len(fails)}'
            if rca == 0 and rcb == 0 and not fails and (abs(rel) > a.nsig * er or er <= a.floor): stop = True; msg += ' STOP ' + ('separated' if abs(rel) > a.nsig * er else 'floor')
        except Exception as ex: msg += f' | error {ex!r}'
    open(os.path.join(a.ga, f'stopdiff_{a.tag}.txt'), 'a').write(msg + '\n')
    if stop: open(a.stop, 'w').write(msg + '\n')
    if stop or a.once or os.path.exists(a.stop) or time.time() - t0 > a.maxhours * 3600: break
    time.sleep(120)
