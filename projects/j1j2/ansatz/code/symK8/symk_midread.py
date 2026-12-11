"""symk_midread.py RUN [--job J] [--cap 35] [--h100_ratio 10.5] (symK_8x8 production, 3 PK chains): mid-run read every 20 post-burn blocks of the slowest chain.
Reads RUN/PK_j/blocks.jsonl (flushed per block; E_mix.npy is written only at the end), E/site = emix/64, post-burn = rows after the first BURN = 30.
Per read: pooled mean over chains (chain means weighted by their bins-of-10 errors; error = max(combined, scatter)), diff to E_K = -0.4989409(41) (unpaired),
relative diff and its sigma; logs a MIDREAD line to RUN/mid_read.txt.  First read where |diff| >= 3 sigma, and first read where the PK error <= 3e-5 relative
(1.4968e-5/site), are written to RUN/STOP_REASON.txt ('condition met at block n; chains continue to the 256-block floor').  The chains are fixed length
(burn 30 + 256), so they stop at the floor; at the end the watcher's last call writes 'STOP_REASON: final ...'.
Cost check: projected total = sum over chains of 286 x (median s/block) / 3600 A40-h, / h100_ratio = H100-h-eq (h100_ratio 10.5 = K's measured A40 57.6 / H100 5.5 s/block);
if > cap, writes 'STOP_REASON: CAP ...' and scancels job J on Paderborn (only that id).  Not a quotable number: the gate is quotable.py."""
import argparse, glob, json, os, subprocess, time
import numpy as np
EK, dEK, BURN, TOT = -0.4989409, 4.1e-6, 30, 286
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--job', default=None); ap.add_argument('--cap', type=float, default=35.0)
ap.add_argument('--h100_ratio', type=float, default=10.5); ap.add_argument('--final', action='store_true'); ap.add_argument('--EK', type=float, default=EK); ap.add_argument('--floor_rel', type=float, default=3e-5)
a = ap.parse_args(); R = a.run; EK = a.EK
now = time.strftime('%Y-%m-%d %H:%M')
ch = []
for d in sorted(glob.glob(os.path.join(R, 'PK_[0-9]'))):
    f = os.path.join(d, 'blocks.jsonl')
    if not os.path.exists(f): continue
    rows = []
    for x in open(f):
        try: rows.append(json.loads(x))
        except Exception: pass
    ch.append((os.path.basename(d), np.array([r['emix'] for r in rows]) / 64.0, [r['sec'] for r in rows]))
if not ch: raise SystemExit(0)
sr = os.path.join(R, 'STOP_REASON.txt'); srt = open(sr).read() if os.path.exists(sr) else ''
mr = os.path.join(R, 'mid_read.txt'); done = set(int(l.split('post_burn_min ')[1].split()[0]) for l in open(mr) if 'post_burn_min ' in l) if os.path.exists(mr) else set()
# cost
secs = [np.median(s[1:]) if len(s) > 1 else np.nan for _, _, s in ch]
if all(np.isfinite(secs)) and len(ch) == 3:
    a40h = sum(TOT * s for s in secs) / 3600; h100 = a40h / a.h100_ratio
    if h100 > a.cap and 'CAP' not in srt:
        open(sr, 'a').write(f'{now} STOP_REASON: CAP projected {h100:.1f} H100-h-eq ({a40h:.0f} A40-h, s/block {[round(float(s), 1) for s in secs]}) > cap {a.cap}; job {a.job} cancelled\n')
        if a.job: subprocess.run(['timeout', '60', 'ssh', '-o', 'BatchMode=yes', '-o', 'HostName=login4', 'paderborn', f'export PATH=/opt/software/slurm/25.11.8-1/bin:$PATH; scancel {a.job}'])
else: a40h = h100 = float('nan')
post = [e[BURN:] for _, e, _ in ch]; nmin = min(len(p) for p in post)
if len(ch) < 3 or nmin < 20: raise SystemExit(0)
mark = (nmin // 20) * 20
if mark in done and not a.final: raise SystemExit(0)
ms, es = [], []
for p in post:
    n = len(p) // 10 * 10; b = p[:n].reshape(-1, 10).mean(1); ms.append(p.mean()); es.append(b.std(ddof=1) / np.sqrt(len(b)))
ms, es = np.array(ms), np.array(es); w = 1 / es ** 2; m = np.sum(w * ms) / np.sum(w); e_comb = 1 / np.sqrt(np.sum(w)); e_sc = ms.std(ddof=1) / np.sqrt(len(ms))
e = max(e_comb, e_sc); d = m - EK; s = np.hypot(e, dEK); chi2 = float(np.sum((ms - m) ** 2 / es ** 2) / (len(ms) - 1))
line = (f'{now} MIDREAD post_burn_min {nmin} E_PK/site {m:.7f} +- {e:.1e} (comb {e_comb:.1e}, scatter {e_sc:.1e}, chains {[round(float(x), 7) for x in ms]}, chi2/dof {chi2:.2f}); '
        f'PK-K {d:+.2e} +- {s:.1e} = {d / s:+.1f} sigma, relative {d / abs(EK):+.2e} +- {s / abs(EK):.1e}; PK err relative {e / abs(EK):.1e}; projected {h100:.1f} H100-h-eq ({a40h:.0f} A40-h)')
open(mr, 'a').write(line + '\n'); print(line)
if abs(d / s) >= 3 and '3SIGMA' not in srt:
    open(sr, 'a').write(f'{now} STOP_REASON: 3SIGMA condition met at post_burn_min {nmin} ({d / s:+.1f} sigma); chains continue to the 256-block floor\n')
if e / abs(EK) <= a.floor_rel and 'FLOOR' not in srt:
    open(sr, 'a').write(f'{now} STOP_REASON: ERROR FLOOR 3e-5 relative met at post_burn_min {nmin} (PK err {e / abs(EK):.1e} relative); chains continue to the 256-block floor\n')
if a.final:
    open(sr, 'a').write(f'{now} STOP_REASON: final: chains ran to post-burn {[len(p) for p in post]} (floor 256 per chain, fixed length); conditions above\n')
