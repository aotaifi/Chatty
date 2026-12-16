"""fs_pass.py DAT OUT RUNDIR: exact moment pass at the base point (gradient g, tangent covariance S of the f block, Jastrow moments, <G^2>), from one representative per point-group orbit
(P psi and its derivatives are constant on orbits; weights n x orbit size).  START/END = positions in the orbit-representative list (default: all); resumable (OUT/moments_ckpt_<START>_<END>.npz)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fs_lib as F, symk6lib as S
DAT, OUT, RUNDIR = sys.argv[1:4]; NT = int(os.environ.get('NUMBA_NUM_THREADS', '1')); T0 = time.time(); CH = int(os.environ.get('CHUNK', '4096'))
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS pass', *a, flush=True)
b = json.load(open(f'{RUNDIR}/base.json')); z = np.load(f'{OUT}/base.npz')
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy').astype(np.float64); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); pidx = np.load(f'{DAT}/pidx.npy')
ids, osz = F.orbit_info(pidx); NO = len(ids); log('orbit representatives', NO, 'sum n*size', float(np.sum(n[ids] * osz)))
PART = os.environ.get('PART')
if PART: i_, k_ = (int(x) for x in PART.split('/')); LO, HI = i_ * NO // k_, (i_ + 1) * NO // k_
else: LO = int(os.environ.get('START', '0')); HI = int(os.environ.get('END', str(NO)))
TAG = f'{LO}_{HI}'
class Sec: pass
sec = Sec(); sec.R = R; sec.n = n; sec.D = len(R)
ctx = F.Ctx.__new__(F.Ctx); ctx.geo = geo; ctx.sec = sec; ctx.N = geo.N; ctx.log = log; ctx.scale = b['scale']; ctx.jast = F.Jast(geo.L); ctx.pidx = pidx
BUD = float(os.environ.get('BUDGET_CH_RANGE', '1e9'))
def guard(sec_per_cfg):
    proj = sec_per_cfg * (HI - LO) / 3600 * NT
    log('projected core-h for this range', round(proj, 1), 'budget', BUD)
    if proj > BUD: log('ABORT: over budget'); sys.exit(3)
ctx.rate_guard = guard
st = dict(psi=z['psi'], sqrt_nrm=b['sqrt_nrm']); f = np.load(f'{OUT}/f_base.npy')
MOM = os.environ.get('FS_MOM', OUT); os.makedirs(MOM, exist_ok=True)
lz = np.load(os.environ.get('FS_GX', f'{OUT}/lazy.npz')); LZ = [int(x) for x in lz['ms']]; gx = np.ascontiguousarray(np.stack([lz[f'gm{m}'] for m in LZ], 1)); del lz
mom = F.moments_orb(ctx, f, st, z['gtrue'], ids, osz, gx=gx, chunk=CH, ckpt=f'{MOM}/moments_ckpt_{TAG}.npz', every=int(os.environ.get('EVERY', '100')), lo0=LO, hi0=HI)
mom.save(f'{MOM}/moments_{TAG}.npz'); log('DONE', dict(core_h=(time.time() - T0) / 3600 * NT, next=mom.next, n_orbit_reps_total=NO))
