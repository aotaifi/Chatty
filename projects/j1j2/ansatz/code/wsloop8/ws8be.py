"""ws8be.py: backend of the heavy numba operations: Local (this process, numba threads) or Pool (ws8pool tasks on th-ws / th-night workers), chosen by env WS_POOL=<dir>."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S
import ws8pool as PL


def chunks(n, k): return [(a, min(n, a + k)) for a in range(0, n, k)]


class Local:
    name = 'local'
    def values(self, f, codes): return S.values([f], codes)[:, 0]
    def hpsi(self, f, c, codes, full=True): return W.hpsi_im([f], [c], codes, W.IMF if full else W.IM1)
    def walk(self, f, c, codes, nsweep, rng):
        out, acc, att, dr = S.walk(np.array([f]), np.array([c]), codes, int(nsweep) * len(S.BI), rng.integers(1, 2 ** 62, len(codes)).astype(np.uint64)); return out, float(acc.sum() / max(1, att.sum())), float(dr.max())
    def tsamp(self, st, codes, nsweep, rng): return W.walk_t(st, codes, nsweep, rng)
    def jtj(self, f, codes, tt, w, c, chunk=16384):
        P = S.NX + 1; JTJ = np.zeros((P, P)); g = np.zeros(P); v = np.empty(len(codes)); sw = np.sqrt(w)
        for a, b in chunks(len(codes), chunk):
            vv, J, _ = S.valjac(f, codes[a:b]); v[a:b] = vv; r = vv * c - tt[a:b]; Jm = np.concatenate([sw[a:b, None] * (c * J), (sw[a:b] * vv)[:, None]], 1); JTJ += Jm.T @ Jm; g += Jm.T @ (sw[a:b] * r)
        return v, JTJ, g
    def quantF(self, f, codes): return W.quant(codes, f, W.IMF)
    def feats(self, f, codes):
        import ws8feat as FE; v, ft, nl, ns = FE.feats(f, codes); return v, ft, nl
    def logder(self, f, c, codes, full=True):
        import ws8r2 as R2
        return R2.logder(f, c, codes, W.IMF if full else W.IM1)


class PoolBE(Local):
    name = 'pool'
    def __init__(self, d): self.P = PL.Pool(d, log=W.log)
    def values(self, f, codes, chunk=1500):
        r = self.P.map('values', [({}, dict(f=f, codes=codes[a:b])) for a, b in chunks(len(codes), chunk)], tag=' values'); return np.concatenate([x['v'] for x in r])
    def hpsi(self, f, c, codes, full=True, chunk=800):
        r = self.P.map('hpsi', [(dict(full=full), dict(f=f, c=np.array(c), codes=codes[a:b])) for a, b in chunks(len(codes), chunk)], tag=' hpsi'); return np.concatenate([x['P'] for x in r]), np.concatenate([x['H'] for x in r])
    def walk(self, f, c, codes, nsweep, rng, per=16):
        sd = rng.integers(1, 2 ** 62, len(codes)).astype(np.uint64)
        r = self.P.map('walk', [(dict(nsweep=int(nsweep)), dict(f=f, c=np.array(c), codes=codes[a:b], seeds=sd[a:b])) for a, b in chunks(len(codes), per)], tag=' walk')
        return np.concatenate([x['codes'] for x in r]), float(sum(x['acc'].sum() for x in r) / max(1, sum(x['att'].sum() for x in r))), float(max(x['drift'].max() for x in r))
    def tsamp(self, st, codes, nsweep, rng, per=32):
        r = self.P.map('tsamp', [(dict(alpha=st.alpha, c=st.c, EP=st.EP, nsweep=int(nsweep), seed=int(rng.integers(1, 2 ** 31))), dict(codes=codes[a:b])) for a, b in chunks(len(codes), per)], tag=' tsamp')
        return np.concatenate([x['codes'] for x in r]), float(np.mean([float(x['acc']) for x in r]))
    def feats(self, f, codes, chunk=256):
        r = self.P.map('feat', [({}, dict(f=f, codes=codes[a:b])) for a, b in chunks(len(codes), chunk)], tag=' feat'); return np.concatenate([x['val'] for x in r]), np.concatenate([x['feat'] for x in r]), np.concatenate([x['nul'] for x in r])
    def quantF(self, f, codes, chunk=400):
        r = self.P.map('quantF', [({}, dict(f=f, codes=codes[a:b])) for a, b in chunks(len(codes), chunk)], tag=' quantF'); return {k: np.concatenate([x[k] for x in r]) for k in ('psi', 'h', 'SK', 'VA', 'hxx')}
    def jtj(self, f, codes, tt, w, c, chunk=3000):
        r = self.P.map('jtj', [({}, dict(f=f, codes=codes[a:b], tt=tt[a:b], w=w[a:b], c=np.array(c))) for a, b in chunks(len(codes), chunk)], tag=' jtj')
        return np.concatenate([x['v'] for x in r]), sum(x['JTJ'] for x in r), sum(x['g'] for x in r)
    def logder(self, f, c, codes, full=True, chunk=512):
        r = self.P.map('logder', [(dict(full=full), dict(f=f, c=np.array(c), codes=codes[a:b])) for a, b in chunks(len(codes), chunk)], tag=' logder'); return np.concatenate([x['val'] for x in r]), np.concatenate([x['O'] for x in r])


def backend():
    d = os.environ.get('WS_POOL'); return PoolBE(d) if d else Local()
