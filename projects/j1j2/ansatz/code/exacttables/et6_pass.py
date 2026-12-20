"""et6_pass.py DAT RUNDIR [--bench N]: EXACT TABLES item 3 at exact 6x6 (seed frame).  One pass over all 15,804,956 point-orbit representatives of the T x flip sector (weights W = n * orbit size) of
the fully projected pair product rpT1_pp_17163493 (f only).  Per block: fused kernel (et6_lib) -> columns [val, Jac(1296), S_b(144 seed bonds), Dbl(pairs), r, null1, null2]; accumulates the exact Gram
G = sum_u W_u X_u^T X_u (so every share is exact in the physical metric) and checks eq. 4 row by row.  r = (H - E) psi from the stored exact tables (hv.npz).
Stage 0 picks the first M seed bonds from a 1.5% random subsample (cheap), doubles are built on pairs of them; the exact greedy picks are compared afterwards (et6_post.py).
Outputs: DAT/G.npz (Gram + layout + stats; this is the saved tangent block: GTT, GT r, GT psi for later runs), RUNDIR/pass.json."""
import os, sys, json, time, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy')); sys.path.insert(0, os.path.join(HERE, '..', 'fngrad'))
import anat_lib as A, et6_lib as E
DAT, RUN = sys.argv[1], sys.argv[2]; BENCH = int(sys.argv[sys.argv.index('--bench') + 1]) if '--bench' in sys.argv else 0
M = int(os.environ.get('ET6_M', '12')); FRAC = float(os.environ.get('ET6_FRAC', '0.015')); BLK = int(os.environ.get('ET6_BLK', '2048')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS et6', *a, flush=True)
os.makedirs(DAT, exist_ok=True); os.makedirs(RUN, exist_ok=True)
SYM = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'
f = np.load(f'{FS}/f_base.npy'); lat = A.Lat(6); NB = lat.nb; N = 36; MSb, PSb, MMb = E.bond_tables(lat)
R = np.load(f'{SYM}/R.npy', mmap_mode='r'); n = np.load(f'{SYM}/n.npy')
if os.path.exists(f'{DAT}/ids.npz'): z = np.load(f'{DAT}/ids.npz'); ids, osz = z['ids'], z['osz']
else:
    import fs_lib as F
    pidx = np.load(f'{SYM}/pidx.npy'); ids, osz = F.orbit_info(pidx); del pidx; np.savez(f'{DAT}/ids.npz', ids=ids, osz=osz)
W = n[ids].astype(np.float64) * osz; NR = len(ids); log('orbit reps', NR, 'weight sum', W.sum())
psi = np.load(f'{FS}/base.npz')['psi']; hv = np.load(f'{FS}/hv.npz'); Hp = hv['gm0']; Eb = float(hv['Ebar']); psi_i = psi[ids]; Hp_i = Hp[ids]; del psi, Hp
JB = lat.JB; sJ = JB.sum(); log('Ebar', Eb, 'E check sum', float(np.sum(W * psi_i * Hp_i) / np.sum(W * psi_i ** 2)))
def tables(pairs): return E.pair_tables(lat, pairs) if pairs else (np.zeros((0, 2, 4), np.int64), np.zeros((0, 2, 4), np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64))
class Acc:
    def __init__(s, ncol): s.G = np.zeros((ncol, ncol)); s.st = dict(eq4_max=0.0, eq4_broken_max=0.0, eq4_scale=0.0, kappa_dev=0.0, nsing=0, rows=0, kappa0=None)
def run_rows(sel, wmul, pairs, acc, broken=0):
    MSd, PSd, MMd, NVd = tables(pairs); npair = len(pairs)
    for lo in range(0, len(sel), BLK):
        s_ = sel[lo:lo + BLK]; codes = np.ascontiguousarray(R[ids[s_]]).astype(np.uint64)
        val, Jac, S, Dbl, ns = E.fused(f, codes, lat.IMG, lat.FL, MSb, PSb, MMb, MSd, PSd, MMd, NVd, broken)
        kap = psi_i[s_] / val; ok = np.abs(val) > 1e-300
        if acc.st['kappa0'] is None: acc.st['kappa0'] = float(np.median(kap[ok]))
        k0 = acc.st['kappa0']; acc.st['kappa_dev'] = max(acc.st['kappa_dev'], float(np.abs(kap[ok] / k0 - 1).max()))
        Hv = Hp_i[s_] / k0; rv = (Hp_i[s_] - Eb * psi_i[s_]) / k0
        pred = -sJ / 4 * val - 0.5 * S @ JB; predb = -sJ / 4 * val + 0.5 * S @ JB
        acc.st['eq4_max'] = max(acc.st['eq4_max'], float(np.abs(pred - Hv).max())); acc.st['eq4_broken_max'] = max(acc.st['eq4_broken_max'], float(np.abs(predb - Hv).max())); acc.st['eq4_scale'] = max(acc.st['eq4_scale'], float(np.abs(Hv).max()))
        rng = np.random.default_rng(1000 + int(s_[0])); X = np.concatenate([val[:, None], Jac, S, Dbl[:, :npair], rv[:, None], rng.standard_normal((len(s_), 2))], 1)
        sw = np.sqrt(W[s_] * wmul)[:, None]; Y = X * sw; acc.G += Y.T @ Y; acc.st['nsing'] += int(ns); acc.st['rows'] += len(s_)
LAY = lambda npair: dict(val=0, jac=(1, 1297), S=(1297, 1297 + NB), dbl=(1297 + NB, 1297 + NB + npair), r=1297 + NB + npair, null=(1298 + NB + npair, 1300 + NB + npair))
if BENCH:
    import numba as nb
    sel = np.sort(np.random.default_rng(5).choice(NR, BENCH, replace=False)); pairs = list(itertools.combinations(range(M), 2)); a = Acc(1300 + NB + len(pairs)); run_rows(sel[:64], 1.0, pairs, a)
    t = time.time(); a = Acc(1300 + NB + len(pairs)); run_rows(sel, 1.0, pairs, a); dt = time.time() - t; per = dt * nb.get_num_threads() / BENCH
    out = dict(bench_rows=BENCH, M=M, npairs=len(pairs), threads=nb.get_num_threads(), core_s_per_row=per, projected_core_h=per * NR / 3600, stats=a.st, host=os.uname().nodename)
    json.dump(out, open(f'{RUN}/bench_M{M}.json', 'w'), indent=1); log('BENCH', json.dumps(out)); sys.exit(0)
# ---- stage 0: picks from a subsample (importance weights 1/FRAC)
pk = f'{RUN}/picks.json'
if not os.path.exists(pk):
    import et6_post as P
    sel = np.sort(np.random.default_rng(11).choice(NR, int(FRAC * NR), replace=False)); a = Acc(1300 + NB); run_rows(sel, 1.0 / FRAC, [], a)
    picks = P.greedy_picks(a.G, LAY(0), 16); json.dump(dict(picks=picks, frac=FRAC, rows=len(sel)), open(pk, 'w')); log('stage0 picks', picks)
if os.environ.get('ET6_STAGE0_ONLY'): sys.exit(0)
picks = json.load(open(pk))['picks']; pairs = list(itertools.combinations(picks[:M], 2)); lay = LAY(len(pairs)); ncol = lay['null'][1]
ck = f'{DAT}/G_ckpt.npz'; acc = Acc(ncol); nxt = 0
if os.path.exists(ck):
    z = np.load(ck, allow_pickle=True); acc.G = z['G']; acc.st = json.loads(str(z['st'])); nxt = int(z['nxt']); log('resume at', nxt)
LIM = int(os.environ.get('ET6_LIMIT', '0')); CH = BLK * 16; allrows = np.arange(LIM if LIM else NR); NR = len(allrows)
for lo in range(nxt, NR, CH):
    run_rows(allrows[lo:lo + CH], 1.0, pairs, acc); nx = min(NR, lo + CH)
    np.savez(ck + '.tmp.npz', G=acc.G, st=json.dumps(acc.st), nxt=nx); os.replace(ck + '.tmp.npz', ck)
    if (lo // CH) % 20 == 0: log(f'rows {nx}/{NR} eq4 {acc.st["eq4_max"]:.3e}/{acc.st["eq4_scale"]:.3e} wall/row {(time.time() - T0) / max(nx - nxt, 1):.4f}s')
np.savez(f'{DAT}/G.npz', G=acc.G, layout=json.dumps(lay), pairs=np.array(pairs), picks=np.array(picks), stats=json.dumps(acc.st), Ebar=Eb, wsum=W.sum(), kappa0=acc.st['kappa0'])
json.dump(dict(stats=acc.st, layout=lay, pairs=pairs, picks=picks, wall_s=time.time() - T0), open(f'{RUN}/pass.json', 'w'), indent=1, default=float); log('PASS DONE eq4', acc.st)
