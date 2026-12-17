"""ws8r5ops.py: extra task-pool ops for ROUND 5 PRE-SCORE 8x8 (ws8r5.py).  Same worker as ws8pool.py (task files in POOL/q), with four more ops, no change to ws8pool.py:
  sdjac    f, a, bonds, codes -> v (Phi), S (copy values), J (d Phi / d x_q, 2016 upper-triangle parameters, copies tied to f, a fixed)          [ws8sdlib.evaluate jac=True]
  zbraw    f, codes, nul -> val = P D_f, Z (K, 256) = P D_(Q_b f Q_b^T) and Zn (K, ns) = P D_(f + R_q), both RAW (not divided by val)                 [ws8seed.pp_zb]
  walkrows fs, cs, codes (walkers), seeds -> burn nburn sweeps, then nrows rows every thin sweeps                                                    [ppsum8lib.walk]
  nbr      fs, cs, codes (rows) -> psi, H psi at each row and at every neighbour y_b (one antiparallel bond flipped; nan for parallel bonds)         [ws8lib.hpsi_im]
Worker: python3 ws8r5ops.py worker POOL [idle_minutes]  (ws8pool.worker with run_op replaced by a wrapper that knows these ops and falls back to ws8pool.run_op)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8pool as PL
_ORIG_RUN_OP = PL.run_op


def neighbours(codes):
    """neighbour codes of every row: (n, 256) uint64 and a mask of antiparallel bonds (the others are not neighbours)."""
    import ppsum8lib as S
    codes = np.ascontiguousarray(codes, np.uint64); one = np.uint64(1); Y = np.zeros((len(codes), len(S.BI)), np.uint64); M = np.zeros((len(codes), len(S.BI)), bool)
    for b in range(len(S.BI)):
        p = np.uint64(S.BI[b]); q = np.uint64(S.BJ[b]); anti = ((codes >> p) & one) != ((codes >> q) & one)
        Y[:, b] = np.where(anti, codes ^ (one << p) ^ (one << q), codes); M[:, b] = anti
    return Y, M


def run_op2(op, meta, z):
    import ws8lib as W, ppsum8lib as S
    if op == 'sdjac':
        import ws8sdlib as SD
        sd = SD.Seeds('bond', bonds=z['sd_bonds']); v, Sv, J, ns = SD.evaluate(z['f'], sd, np.array(z['a'], float), z['codes'], jac=True); return dict(v=v, S=Sv, J=J, nsing=np.array(ns))
    if op == 'zbraw':
        import ws8seed as SB
        nul = z['nul'] if 'nul' in z and z['nul'].size else np.zeros((0, 2, S.N))
        val, Z, Zn, ns = SB.pp_zb(np.ascontiguousarray(z['f'], float), np.ascontiguousarray(z['codes'], np.uint64), S.IMG, S.FL, S.BI, S.BJ, np.ascontiguousarray(nul, float))
        return dict(val=val, Z=Z, Zn=Zn, nsing=np.array(ns))
    if op == 'walkrows':
        cur = np.ascontiguousarray(z['codes'], np.uint64); rng = np.random.default_rng(int(meta['seed'])); nb = len(S.BI); acc = 0; att = 0; dmax = 0.0
        def adv(ns, cur):
            out, a, at, dr = S.walk(z['fs'], z['cs'], cur, int(ns) * nb, rng.integers(1, 2 ** 62, len(cur)).astype(np.uint64)); return out, int(a.sum()), int(at.sum()), float(dr.max())
        cur, a, at, dr = adv(meta['nburn'], cur); acc += a; att += at; dmax = max(dmax, dr); rows = []
        for r in range(int(meta['nrows'])):
            cur, a, at, dr = adv(meta['thin'], cur); acc += a; att += at; dmax = max(dmax, dr); rows.append(cur.copy())
        return dict(rows=np.stack(rows), codes=cur, acc=np.array(acc), att=np.array(att), drift=np.array(dmax))
    if op == 'nbr':
        codes = np.ascontiguousarray(z['codes'], np.uint64); n = len(codes); Y, M = neighbours(codes); P0, H0 = W.hpsi_im(z['fs'], z['cs'], codes, W.IMF)
        idx = np.nonzero(M)  # (row, bond)
        Py = np.full((n, len(S.BI)), np.nan); Hy = np.full((n, len(S.BI)), np.nan)
        if len(idx[0]):
            p, h = W.hpsi_im(z['fs'], z['cs'], Y[idx], W.IMF); Py[idx] = p; Hy[idx] = h
        return dict(P0=P0, H0=H0, Py=Py, Hy=Hy)
    return _ORIG_RUN_OP(op, meta, z)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        PL.run_op = run_op2; PL.worker(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 60.0)
