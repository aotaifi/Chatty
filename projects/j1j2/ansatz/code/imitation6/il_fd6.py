"""il_fd6.py DAT BASE_OUT OUT RUN: second finite-difference step for KNOWN 2 at 6x6 (eps from env EPS_FD list), same directions as il_drive6 (c/|c| and a seed-11 random unit vector); c from OUT/pass_s2_merged.npz."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ilib as I, fs_lib as F, symk6lib as S
DAT, BOUT, OUT, RUN = sys.argv[1:5]; T0 = time.time(); NT = int(os.environ.get('NUMBA_NUM_THREADS', '16'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS fd6', *a, flush=True)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5); N = geo.N
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0'])
b = json.load(open('/project/theorie/a/A.Otaifi/runs/j1j2/ampstep_6x6/fnslope_pp/base.json')); z = np.load(f'{BOUT}/base.npz'); f0 = np.load(f'{BOUT}/f_base.npy')
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=lambda *a: None, scale=b['scale']); st0 = dict(psi=z['psi'], phi=z['phi']); tF0 = I.target_F(sec, st0)
zz = np.load(f'{OUT}/pass_s2_merged.npz'); S0, c0, Ov0, _ = I.analyse({k: zz[k] for k in zz.files}); c0 = c0[0]
log('setup done')
rng = np.random.default_rng(11); u1 = c0 / np.linalg.norm(c0); u2 = rng.standard_normal(N * N); u2 /= np.linalg.norm(u2); out = []
for e in [float(x) for x in os.environ.get('EPS_FD', '2e-5').split(',')]:
    for lab, u in (('along_c', u1), ('random', u2)):
        ov = {}
        for sg in (1, -1): ov[sg] = I.overlap(sec, tF0, ctx.psi_raw(f0 + sg * e * u.reshape(N, N))); log('table', lab, sg, ov[sg])
        fd = (ov[1] - ov[-1]) / (2 * e); an = float(c0 @ u); out.append(dict(dir=lab, eps=e, fd=fd, c_dot_u=an, rel_err=abs(fd - an) / abs(an), core_h=(time.time() - T0) / 3600 * NT)); log(out[-1])
        json.dump(out, open(f'{RUN}/fd_extra.json', 'w'), indent=1)
log('FD6 DONE')
