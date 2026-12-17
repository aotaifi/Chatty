"""ws8bf_build.py DAT OUT: stage 1 of ADAPTIVE BACKFLOW SCORE (item 92d).  Existing state psi_3 (psi3_ctrl.npz) and its existing Born rows (r4fit/rnd_r4_c0 : rnd_r4_pool, the r4/prep rows).
Writes into DAT (scratch): base.npz (el, P, O 2016 log-derivatives, Jastrow classes, 256 bond-copy ratios z_b), dict_T.npy / null_T.npy (rows x nT float64, resumable by chunk), tables.npz;
into OUT: known.json (E_L identity of ANSWER eq. 4, bond-level eq. 19 check with its broken sign)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S, ws8be, ws8seed as SD, ws8bf_lib as B
from ws8r2 import groups
BE = ws8be.backend(); log = W.log
DATA = '/scratch/a/A.Otaifi/wsloop_8x8_data'
PSI = f'{DATA}/psi3_ctrl.npz'; ROWS = f'{DATA}/r4fit/rnd_r4_c0.npz:{DATA}/r4fit/rnd_r4_pool.npz'
STEP = 2048


def load_rows():
    ws, gs, off = [], [], 0
    for fn in ROWS.split(':'):
        r = np.load(fn); ws.append(r['rows']); gs.append(r['gid'] + off); off += int(r['gid'].max()) + 1
    return np.concatenate(ws).astype(np.uint64), np.concatenate(gs)


def jastrow(w):
    sig = S.unpack(w).astype(float); cls = {}
    for i in range(64):
        for j in range(i + 1, 64):
            dx = abs(i % 8 - j % 8); dy = abs(i // 8 - j // 8); dx = min(dx, 8 - dx); dy = min(dy, 8 - dy); cls.setdefault((max(dx, dy), min(dx, dy)), []).append((i, j))
    keys = sorted(cls)
    return np.stack([np.sum(sig[:, [p[0] for p in cls[k]]] * sig[:, [p[1] for p in cls[k]]], 1) for k in keys], 1), keys


def main():
    DAT, OUT = sys.argv[1], sys.argv[2]; os.makedirs(DAT, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    z = np.load(PSI); f, c = np.array(z['f']), float(z['c']); w, gid = load_rows(); n = len(w); tr, he = groups(gid)
    log(f'rows {n} train {len(tr)} held {len(he)} psi {PSI} rows {ROWS}')
    tab = B.build_tables(); log(f"tables: nT {tab['nT']} nD4 {tab['nD4']} items {int(tab['nit'].sum())}")
    np.savez(f'{DAT}/tables.npz', D4of=tab['D4of'], nT=tab['nT'], nD4=tab['nD4'], itemcol=tab['itemcol'], o1=tab['o1'], o2=tab['o2'], nit=tab['nit'])
    base = f'{DAT}/base.npz'
    if not os.path.exists(base):
        P, H = BE.hpsi(f, c, w); log('hpsi done'); val, O = BE.logder(f, c, w, full=True); log('logder done'); Fj, jk = jastrow(w)
        Zb = np.zeros((n, 256)); nsing = 0
        for a in range(0, n, STEP):
            v, zb, zn, ns = SD.seeds(f, w[a:a + STEP], np.zeros((0, 2, 64))); Zb[a:a + STEP] = zb; nsing += ns
            assert np.allclose(v * c, P[a:a + STEP], rtol=1e-9); log(f'seeds {a}/{n}')
        np.savez(base, P=P, H=H, O=O, Fj=Fj, Zb=Zb, nsing=nsing, gid=gid, w=w)
    q = np.load(base); P, H, O, Zb = q['P'], q['H'], q['O'], q['Zb']; el = H / P
    # ---- KNOWN CASE 1: E_L psi = -(sum J/4) psi - 1/2 sum J_b z_b psi (ANSWER eq. 4)
    JB = S.JB; sJ = float(JB.sum()); pred = -sJ / 4 - 0.5 * (Zb @ JB); brk = -sJ / 4 + 0.5 * (Zb @ JB)
    kn = dict(eq4=dict(max_rel_resid=float((np.abs(pred - el) / np.abs(el)).max()), max_rel_resid_broken_sign=float((np.abs(brk - el) / np.abs(el)).max()), nsing_images=int(q['nsing'])))
    log('EQ4 ' + json.dumps(kn['eq4']))
    # ---- KNOWN CASE 2: eq. 19, bond level, on 8192 rows (first 4096 of c0 spread + pool): random subset with fixed seed
    rng = np.random.default_rng(19); sel = np.sort(rng.choice(n, 8192, replace=False)); t0 = time.time()
    val, X, Xp, Dp, J, ns = B.bondfirst(f, w[sel]); log(f'bondfirst {time.time() - t0:.0f}s nsing {ns}')
    Os = O[sel]; BI, BJ = S.BI, S.BJ; DOs = np.zeros_like(Dp)
    for b in range(256):
        v = np.zeros(64); v[BI[b]] = 1; v[BJ[b]] = -1; wv = -f @ v - f[BI[b], BJ[b]] * v; Dl = np.outer(v, wv) + np.outer(wv, v)
        DOs[:, b] = Os @ Dl[S.IU, S.JU]
    nrm = lambda a: float(np.linalg.norm(a))
    rowres = np.abs(X - (Dp + 1 + J)).max(0); rowres_brk = np.abs(Xp - (Dp + 1 + J)).max(0)
    kn['eq19_rowwise'] = dict(dprime_vs_tangent_maxabs=float(np.abs(Dp - DOs).max()), X_minus_Dp_1_J_maxabs=float(rowres.max()), X_minus_Dp_1_J_maxabs_broken_sign=float(rowres_brk.min()), scale_X=float(np.abs(X).max()))
    # projected form: (1-Pi) X_b vs (1-Pi) J_b, Pi = [1, O] fitted on 8192 rows, ridge 1e-10 x trace/dim
    A = np.concatenate([np.ones((len(sel), 1)), Os], 1); G = A.T @ A; sc = np.trace(G) / G.shape[0]; Gi = np.linalg.solve(G + 1e-10 * sc * np.eye(G.shape[0]), A.T)
    res = lambda Y: Y - A @ (Gi @ Y)
    RX, RJ, RXp = res(X), res(J), res(Xp)
    rel = np.array([nrm(RX[:, b] - RJ[:, b]) / nrm(RJ[:, b]) for b in range(256)]); relb = np.array([nrm(RXp[:, b] - RJ[:, b]) / nrm(RJ[:, b]) for b in range(256)])
    kn['eq19_projected'] = dict(n_rows=int(len(sel)), rel_diff_max=float(rel.max()), rel_diff_median=float(np.median(rel)), rel_diff_broken_sign_min=float(relb.min()), rel_diff_broken_sign_median=float(np.median(relb)),
                                norm_normal_J_over_norm_J_median=float(np.median([nrm(RJ[:, b]) / nrm(J[:, b]) for b in range(256)])))
    json.dump(kn, open(f'{OUT}/known.json', 'w'), indent=1); log('KNOWN ' + json.dumps(kn))
    # ---- dictionaries (resumable by chunk)
    for name, mode in (('dict_T', 0), ('null_T', 1)):
        fn = f'{DAT}/{name}.npy'; pf = f'{DAT}/{name}.progress'
        done = int(open(pf).read()) if os.path.exists(pf) else 0
        mm = np.lib.format.open_memmap(fn, mode='r+' if os.path.exists(fn) else 'w+', dtype=np.float64, shape=(n, tab['nT']))
        for a in range(done, n, STEP):
            t0 = time.time(); v, C, ns = B.dict_cols(f, w[a:a + STEP], tab, mode=mode); assert np.allclose(v * c, P[a:a + STEP], rtol=1e-9)
            mm[a:a + STEP] = C; mm.flush(); open(pf, 'w').write(str(min(n, a + STEP))); log(f'PROGRESS {name} {a + STEP}/{n} nsing {ns} {time.time() - t0:.0f}s')
        del mm
    log('BUILD DONE')


if __name__ == '__main__': main()
