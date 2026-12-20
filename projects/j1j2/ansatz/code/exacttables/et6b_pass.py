"""et6b_pass.py DAT RUNDIR SHIM [--bench N]: class-A backflow at exact 6x6 (item B).  One pass over all 15,804,956 orbit reps (weights W = n * orbit size) of the fully projected pair product (f only), rewritten kernel et6b_lib.dict2.
Columns X = [dict (all-site pair and single features, translation-tied, 11682), T = (val, 1296 pairing derivatives), r = (H - E) psi, 4 null columns (random +-N(0,1) per orbit rep = random target in the same symmetry sector
(A1, K=0, flip, Sz=0; singlet-ness is not imposed))]; accumulates the exact Gram G = sum_u W_u X_u^T X_u.  All in 'val' units (psi = kappa val, kappa constant)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy')); sys.path.insert(0, os.path.join(HERE, '..', 'fngrad'))
import anat_lib as A, et6b_lib as E
DAT, RUN, SHIM = sys.argv[1], sys.argv[2], sys.argv[3]; BENCH = int(sys.argv[sys.argv.index('--bench') + 1]) if '--bench' in sys.argv else 0
BLK = int(os.environ.get('ET6B_BLK', '1024')); CKEV = int(os.environ.get('ET6B_CKEV', '256')); T0 = time.time()
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS et6b', *a, flush=True)
os.makedirs(DAT, exist_ok=True); os.makedirs(RUN, exist_ok=True)
SYM = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; AD = '/scratch/a/A.Otaifi/exact_tables_6x6'
f = np.load(f'{FS}/f_base.npy'); lat = A.Lat(6); T = E.build(SHIM, 100); nT = T['nT']; PID, PO = E.image_structure(lat, T['SH']); NC = nT + 1297 + 1 + 4
R = np.load(f'{SYM}/R.npy', mmap_mode='r'); n = np.load(f'{SYM}/n.npy'); z = np.load(f'{AD}/ids.npz'); ids, osz = z['ids'], z['osz']
W = n[ids].astype(np.float64) * osz; NR = len(ids); psi = np.load(f'{FS}/base.npz')['psi']; hv = np.load(f'{FS}/hv.npz'); Hp = hv['gm0']; Eb = float(hv['Ebar']); psi_i = psi[ids]; Hp_i = Hp[ids]; del psi, Hp
LAY = dict(dict=(0, nT), val=nT, jac=(nT + 1, nT + 1297), r=nT + 1297, null=(nT + 1298, nT + 1302)); log('orbit reps', NR, 'columns', NC, 'nT', nT)
LIM = int(os.environ.get('ET6B_LIMIT', '0'))
if LIM: NR = LIM
STORE = os.environ.get('ET6B_STORE_T', '1') == '1'; NBLK = 82   # T = (val, 1296 pairing derivatives) padded to 82 x 16 columns, stored as NBLK files T_blk_XXX.npy of shape (NR, 16) float32 (contiguous block per file, read by item D)
TMM = None
if STORE and not BENCH:
    TMM = []
    for ib in range(NBLK):
        tp = f'{DAT}/T_blk_{ib:03d}.npy'; TMM.append(np.lib.format.open_memmap(tp, mode='r+' if os.path.exists(tp) else 'w+', dtype=np.float32, shape=(NR, 16)))
class St: G = np.zeros((NC, NC)); kappa0 = None; kdev = 0.0; rows = 0; nsing = 0
def run_rows(sel, st, wmul=1.0):
    for lo in range(0, len(sel), BLK):
        s_ = sel[lo:lo + BLK]; codes = np.ascontiguousarray(R[ids[s_]]).astype(np.uint64)
        val, out, Jac, ns = E.dict2(f, codes, lat.IMG, lat.FL, PID, PO, T['O1'], T['O2'], T['nit'], T['itemcol'], T['SH'], T['CLSD'], nT)
        kap = psi_i[s_] / val; ok = np.abs(val) > 1e-300
        if st.kappa0 is None: st.kappa0 = float(np.median(kap[ok]))
        st.kdev = max(st.kdev, float(np.abs(kap[ok] / st.kappa0 - 1).max())); rv = (Hp_i[s_] - Eb * psi_i[s_]) / st.kappa0
        if TMM is not None:
            Tm = np.zeros((len(s_), NBLK * 16), np.float32); Tm[:, 0] = val; Tm[:, 1:1297] = Jac
            for ib in range(NBLK): TMM[ib][s_[0]:s_[-1] + 1] = Tm[:, 16 * ib:16 * ib + 16]
        rng = np.random.default_rng(1000 + int(s_[0])); X = np.concatenate([out, val[:, None], Jac, rv[:, None], rng.standard_normal((len(s_), 4))], 1)
        X *= np.sqrt(W[s_] * wmul)[:, None]; st.G += X.T @ X; st.nsing += int(ns); st.rows += len(s_)
if BENCH:
    import numba as nb
    sel = np.sort(np.random.default_rng(5).choice(NR, BENCH, replace=False)); st = St(); run_rows(sel[:64], st); st = St(); t = time.time(); run_rows(sel, st); dt = time.time() - t; per = dt * nb.get_num_threads() / BENCH
    out = dict(rows=BENCH, threads=nb.get_num_threads(), core_s_per_row=per, projected_core_h=per * NR / 3600, host=os.uname().nodename, kdev=st.kdev, nsing=st.nsing)
    json.dump(out, open(f'{RUN}/bench_b.json', 'w'), indent=1); log('BENCH', json.dumps(out)); sys.exit(0)
ck = f'{DAT}/B_ckpt.npy'; ckm = f'{DAT}/B_ckpt.json'; st = St(); nxt = 0
if os.path.exists(ck) and os.path.exists(ckm):
    m = json.load(open(ckm)); st.G = np.load(ck); st.kappa0 = m['kappa0']; st.kdev = m['kdev']; st.rows = m['rows']; st.nsing = m['nsing']; nxt = m['nxt']; log('resume at', nxt)
CH = BLK * 32
for ci, lo in enumerate(range(nxt, NR, CH)):
    run_rows(np.arange(lo, min(NR, lo + CH)), st); nx = min(NR, lo + CH)
    if ci % CKEV == CKEV - 1 or nx == NR:
        if TMM is not None:
            for mm in TMM: mm.flush()
        np.save(ck + '.tmp.npy', st.G); os.replace(ck + '.tmp.npy', ck); json.dump(dict(kappa0=st.kappa0, kdev=st.kdev, rows=st.rows, nsing=st.nsing, nxt=nx), open(ckm, 'w'))
    if ci % 20 == 0: log(f'rows {nx}/{NR} kdev {st.kdev:.2e} wall {time.time() - T0:.0f}s')
np.save(f'{DAT}/GB.npy', st.G)
if TMM is not None:
    for mm in TMM: mm.flush()
json.dump(dict(layout=LAY, nT=nT, kappa0=st.kappa0, kdev=st.kdev, rows=st.rows, nsing=st.nsing, wsum=float(W.sum()), Ebar=Eb, RANGE2=T['RANGE2'].tolist()), open(f'{DAT}/GB_meta.json', 'w'))
json.dump(dict(rows=st.rows, nsing=st.nsing, wall_s=time.time() - T0), open(f'{RUN}/passb.json', 'w')); log('PASS B DONE')
