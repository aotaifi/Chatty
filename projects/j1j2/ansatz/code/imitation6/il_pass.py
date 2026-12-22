"""il_pass.py DAT OUT TAG PART(i/k): one part of an exact moment pass over the orbit representatives (6x6).  Input OUT/pass_<TAG>_in.npz, output OUT/pass_<TAG>_part<i>.npz."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, symk6lib as S
DAT, OUT, TAG, PART = sys.argv[1:5]; i_, k_ = (int(x) for x in PART.split('/')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS pass {TAG} {PART}', *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); z = np.load(f'{OUT}/orb.npz'); ids, osz = z['ids'], z['osz']
w = np.load(f'{OUT}/pass_{TAG}_in.npz'); NO = len(ids); lo, hi = i_ * NO // k_, (i_ + 1) * NO // k_
P = I.pass_orb(geo, R, n, ids, osz, w['f'], float(w['scale']), float(w['sqrt_nrm']), w['psi_ids'], w['T_ids'], log=log, lo0=lo, hi0=hi)
np.savez(f'{OUT}/pass_{TAG}_part{i_}.npz.tmp.npz', **P); os.replace(f'{OUT}/pass_{TAG}_part{i_}.npz.tmp.npz', f'{OUT}/pass_{TAG}_part{i_}.npz'); log('DONE', dict(core_h=(time.time() - T0) / 3600 * int(os.environ.get('NUMBA_NUM_THREADS', 1))))
