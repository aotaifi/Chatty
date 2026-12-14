"""fg_acc2.py STATE OUT: as fg_acc.py but only the cross moments sOF for the extra forcing columns of fm_STATE.npz (lazy-sweep gradient models, item 4b); saves acc2_STATE_h{0,1}.npz.
(original: fg_acc.py STATE OUT [half]: streaming accumulation of the log-derivative moments over the importance sample of fg_tables.py.
Saves OUT/acc_STATE_h{0,1}.npz : sr = sum r, sO = sum r O, sOO = sum r O O^T (P x P), sOF = sum r O F (P x nF), for two independent halves of the sample (error estimate).
PA = point-group projected network (8 images per configuration)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fglib as FL, symk6lib as S
STATE, OUT = sys.argv[1:3]; CH = int(os.environ.get('CHUNK', '4096')); T0 = time.time(); NT = int(os.environ.get('NUMBA_NUM_THREADS', '1'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS acc', STATE, *a, flush=True)
z = np.load('/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpT4_sr2_17164867/params_final.npz'); P0 = {k: z[k] for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
geo = S.Geo(6, 0.5); sm = np.load(f'{OUT}/samples_{STATE}.npz'); codes = sm['codes']; r = sm['r']; fm = np.load(f'{OUT}/fm_{STATE}.npz'); Fm = fm['F']; NSMP = len(r); nF = Fm.shape[1]
LIM = int(os.environ.get('LIMIT', NSMP)); half = (np.arange(NSMP) % 2)       # interleaved halves (the sample is sorted by index: interleaving keeps both halves spread)
acc = [dict(sr=0.0, sOF=np.zeros((FL.NPAR, nF)), cnt=0) for _ in range(2)]
for lo in range(0, min(NSMP, LIM), CH):
    hi = min(NSMP, LIM, lo + CH); O, _ = FL.O_proj(geo, codes[lo:hi], P0, 'simple', point=(STATE == 'PA'))
    for h in (0, 1):
        m = half[lo:hi] == h; Oh = O[m]; rh = r[lo:hi][m]; a = acc[h]
        a['sr'] += float(rh.sum()); a['sOF'] += (Oh * rh[:, None]).T @ Fm[lo:hi][m]; a['cnt'] += int(m.sum())
    if (lo // CH) % 20 == 0: log(f'{hi}/{NSMP}')
for h in (0, 1): np.savez(f'{OUT}/acc2_{STATE}_h{h}.npz', **acc[h])
log('DONE', {'cores': NT, 'core_h': (time.time() - T0) / 3600 * NT})
