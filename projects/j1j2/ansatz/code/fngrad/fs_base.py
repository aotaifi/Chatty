"""fs_base.py DAT OUT RUNDIR: base state of the FN-slope step.  psi = P(PP) of rpT1_pp_17163493 (full point-group projection, via the translation-projected table and pidx),
E_var and E_FN on the exact 6x6 tables (must reproduce table_PP.json: 6.302157047343037e-5 and 4.7738282682649765e-5 per site to 1e-10), phi, true gradient vector g_true.
Writes OUT/base.npz (psi, phi, gtrue), RUNDIR/base.json."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S
DAT, OUT, RUNDIR = sys.argv[1:4]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS base', *a, flush=True)
PARAMS = '/project/theorie/a/A.Otaifi/Chatty/runs/rbmpp6/runs/rpT1_pp_17163493/params_final.npz'
REC = dict(E_var=6.302157047343037e-05, E_FN=4.7738282682649765e-05)
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0'])
FOVR = os.environ.get('FS_F')
if FOVR: f = np.load(FOVR)
else:
    z = np.load(PARAMS); assert not bool(z['rbm']) and abs(z['Wre']).max() == 0; f = z['f'].copy()
np.save(f'{OUT}/f_base.npy', f)
ctx = F.Ctx(geo, sec, pidx, tol=1e-7, log=log)
st = ctx.state(f); site = ctx.site
g = ctx.gtrue(st); psi = st['psi']; nn = sec.n
res = dict(E_var_site=site(st['E_var']), E_FN_site=site(st['E_FN']), rec=REC, dE_var=site(st['E_var']) - REC['E_var'], dE_FN=site(st['E_FN']) - REC['E_FN'], fn_solve=st['info'],
           scale=ctx.scale, sqrt_nrm=st['sqrt_nrm'], g_dot_psi=float(np.sum(nn * psi * g)), G2_born=float(np.sum(nn * g * g)), norm_check=float(np.sum(nn * psi ** 2)),
           n_zero_psi=int((psi == 0).sum()), min_abs_psi=float(np.abs(psi).min()), core_h=(time.time() - T0) / 3600 * NT)
res['reproduced'] = bool(abs(res['dE_var']) < 1e-10 and abs(res['dE_FN']) < 1e-10) if not FOVR else None
np.savez(f'{OUT}/base.npz', psi=psi, phi=st['phi'], gtrue=g); json.dump(res, open(f'{RUNDIR}/base.json', 'w'), indent=1, default=float)
log('DONE', res)
if not FOVR and not res['reproduced']: log('START ENERGIES NOT REPRODUCED'); sys.exit(4)
