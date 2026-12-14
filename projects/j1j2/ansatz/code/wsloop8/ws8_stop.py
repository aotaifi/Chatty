#!/usr/bin/env python3
"""ws8_stop.py GRADEDIR STOPFILE [--line REL] [--minblocks N]: in-run stop rule of the stored-state FN grade.  Every 120 s reads GRADEDIR/ST_*/blocks.jsonl (E_mix per block, /64, burn 30),
needs >= 2 chains with >= minblocks post-burn blocks, quotable.run_series on the chains; STOP (touch STOPFILE) when QUOTABLE and (|E_rel - line| > 3 sigma  or sigma_rel <= 2e-5),
E_rel relative to K_FN = -0.4989409/site.  Writes GRADEDIR/stop_status.txt each look.  Exits when STOPFILE exists or after --maxhours."""
import os, sys, json, time, glob, argparse
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import numpy as np, quotable as Q
ap = argparse.ArgumentParser(); ap.add_argument('gdir'); ap.add_argument('stop'); ap.add_argument('--line', type=float, default=1.9e-3); ap.add_argument('--minblocks', type=int, default=60)
ap.add_argument('--burn', type=int, default=30); ap.add_argument('--maxhours', type=float, default=10); a = ap.parse_args()
K = -0.4989409; t0 = time.time()
while time.time() - t0 < a.maxhours * 3600 and not os.path.exists(a.stop):
    ser = []; names = []
    for d in sorted(glob.glob(os.path.join(a.gdir, 'ST_*'))):
        p = os.path.join(d, 'blocks.jsonl')
        if not os.path.exists(p): continue
        try: v = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]
        except Exception: continue
        if len(v) - a.burn >= a.minblocks: ser.append(np.array(v[a.burn:])); names.append(os.path.basename(d))
    msg = f'{time.strftime("%F %T")} chains with >= {a.minblocks} post-burn blocks: {names}'
    if len(ser) >= 2:
        n = min(len(s) for s in ser); ser = [s[:n] for s in ser] if False else ser
        try:
            rc, lines = Q.check_series('E_mix/site stored', ser, names=names); val, err, fails, info = Q.run_series(argparse.Namespace(files=names, burn=0, plot=None), ser)
            rel = (val - K) / abs(K); er = err / abs(K); sep = abs(rel - a.line) > 3 * er; small = er <= 2e-5
            msg += f' | rc {rc} E {val:.6f} +- {err:.2e} rel_above_K {rel:.4e} +- {er:.2e} sep_from_line {abs(rel - a.line) / er:.1f} sigma blocks {[len(s) for s in ser]}'
            if rc == 0 and (sep or small): open(a.stop, 'w').write(msg + f' STOP {"separated" if sep else "error"}\n'); msg += ' -> STOP'
        except Exception as ex: msg += f' | error {ex}'
    open(os.path.join(a.gdir, 'stop_status.txt'), 'a').write(msg + '\n'); time.sleep(120)
