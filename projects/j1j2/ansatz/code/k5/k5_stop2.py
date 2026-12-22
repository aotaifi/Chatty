#!/usr/bin/env python3
"""k5_stop2.py STOPFILE --a DIR[,DIR..] --b DIR[,DIR..] --jobs ID[,ID..] [--own-nothing]: stop rule of the K5-K4 extension (amp-lead 2026-12-22).  Arm A = K5 chains (union of the ST_* of the dirs), arm B = K4 chains (k4/grade/t + k5/grade/k4x).
Complete chains only (>= 260 post-burn blocks, burn 30); >= 2 per arm, quotable rc 0 per arm.  D = (E_A - E_B)/|K| unpaired (quotable.run_diff).
STOP (write STOPFILE) when the first holds: |D| >= 3 sigma_D either way; sigma_D <= 0.7e-5; total spend (sacct ElapsedRaw of every ARRAY TASK of --jobs and --prior jobs, A40-16Q slice-h x 1/6.4/5.4) >= 9 H100-h-eq.  Writes the look to stop2.log beside STOPFILE."""
import os, sys, json, glob, argparse, subprocess
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import numpy as np, quotable as Q
ap = argparse.ArgumentParser(); ap.add_argument('stop'); ap.add_argument('--a', required=True); ap.add_argument('--b', required=True); ap.add_argument('--jobs', default=''); ap.add_argument('--prior', default='/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k5/SPEND_JOBS.txt')
ap.add_argument('--minblocks', type=int, default=260); ap.add_argument('--burn', type=int, default=30); ap.add_argument('--nsig', type=float, default=3.0); ap.add_argument('--sig', type=float, default=0.7e-5); ap.add_argument('--cap', type=float, default=9.0); a = ap.parse_args(); K = -0.4989409
def arm(dirs):
    ser, names = [], []
    for g in dirs.split(','):
        for d in sorted(glob.glob(os.path.join(g, 'ST_*')), key=lambda s: int(s.rsplit('_', 1)[1])):
            p = os.path.join(d, 'blocks.jsonl')
            if not os.path.exists(p): continue
            try: v = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]
            except Exception: continue
            if len(v) - a.burn >= a.minblocks: ser.append(np.array(v[a.burn:a.burn + a.minblocks])); names.append(d.rstrip('/') + '/E_mix')
    return ser, names
def spend():
    ids = [x for x in a.jobs.split(',') if x]
    if os.path.exists(a.prior): ids += open(a.prior).read().split()
    if not ids: return 0.0
    out = subprocess.run(['sacct', '-n', '-P', '-X', '-j', ','.join(ids), '-o', 'JobID,ElapsedRaw'], capture_output=True, text=True).stdout
    return sum(float(l.split('|')[1]) for l in out.splitlines() if '|' in l and l.split('|')[1]) / 3600.0 / 6.4 / 5.4
A, na = arm(a.a); B, nb = arm(a.b); sp = spend(); msg = f'{__import__("time").strftime("%F %T")} complete chains K5 {len(A)} K4 {len(B)} | spend {sp:.2f} H100-h-eq'; why = ''
if len(A) >= 2 and len(B) >= 2:
    rca, _ = Q.check_series('A', A, names=na); rcb, _ = Q.check_series('B', B, names=nb)
    ns = argparse.Namespace(a=na, b=nb, paired=False, burn=0, plot=None, name='D', chain_p=None); val, err, fails, info = Q.run_diff(ns, A, B); rel = val / abs(K); er = err / abs(K)
    msg += f' | quotable K5 rc {rca} K4 rc {rcb} | D {rel:.4e} +- {er:.2e} ({abs(rel) / er:.1f} sigma) fails {len(fails)}'
    if rca == 0 and rcb == 0 and not fails:
        if abs(rel) >= a.nsig * er: why = 'separated'
        elif er <= a.sig: why = 'sigma_D'
if not why and sp >= a.cap: why = 'spend cap'
if why: msg += ' STOP ' + why; open(a.stop, 'w').write(msg + '\n')
open(os.path.join(os.path.dirname(a.stop), 'stop2.log'), 'a').write(msg + '\n'); print(msg)
