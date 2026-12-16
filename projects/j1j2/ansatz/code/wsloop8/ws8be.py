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
    def sdval(self, f, sd, a, codes):
        import ws8sdlib as SD; v, Sv, _, ns = SD.evaluate(f, sd, a, codes, jac=False); return v, Sv
    def sdjtj(self, f, sd, a, codes, tt, w, c, chunk=1024):
        import ws8sdlib as SD
        P = S.NX + sd.k + 1; JTJ = np.zeros((P, P)); g = np.zeros(P); v = np.empty(len(codes)); sw = np.sqrt(w)
        for a0, b0 in chunks(len(codes), chunk):
            vv, Sv, J, _ = SD.evaluate(f, sd, a, codes[a0:b0], jac=True); v[a0:b0] = vv; r = vv * c - tt[a0:b0]
            Jm = np.concatenate([sw[a0:b0, None] * (c * J), sw[a0:b0, None] * (c * Sv), (sw[a0:b0] * vv)[:, None]], 1); JTJ += Jm.T @ Jm; g += Jm.T @ (sw[a0:b0] * r)
        return v, JTJ, g
    def walkT(self, fs, cs, codes, nsweep, rng):
        out, acc, att, dr = S.walk(fs, cs, codes, int(nsweep) * len(S.BI), rng.integers(1, 2 ** 62, len(codes)).astype(np.uint64)); return out, float(acc.sum() / max(1, att.sum())), float(dr.max())
    def hpsiT(self, fs, cs, codes): return W.hpsi_im(fs, cs, codes, W.IMF)
    def zb(self, f, codes):
        import ws8seed as SB; v, Z, _, ns = SB.seeds(f, codes); return v, Z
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
    @staticmethod
    def _sdarr(sd):
        return dict(sd_bonds=np.array(sd.bonds)) if sd.kind == 'bond' else dict(sd_u1=sd.u1, sd_u2=sd.u2)
    def sdval(self, f, sd, a, codes, chunk=1200):
        r = self.P.map('sdval', [({}, dict(f=f, a=np.asarray(a, float), codes=codes[a0:b0], **self._sdarr(sd))) for a0, b0 in chunks(len(codes), chunk)], tag=' sdval'); return np.concatenate([x['v'] for x in r]), np.concatenate([x['S'] for x in r])
    def sdjtj(self, f, sd, a, codes, tt, w, c, chunk=1500):
        r = self.P.map('sdjtj', [({}, dict(f=f, a=np.asarray(a, float), codes=codes[a0:b0], tt=tt[a0:b0], w=w[a0:b0], c=np.array(c), **self._sdarr(sd))) for a0, b0 in chunks(len(codes), chunk)], tag=' sdjtj')
        return np.concatenate([x['v'] for x in r]), sum(x['JTJ'] for x in r), sum(x['g'] for x in r)
    def walkT(self, fs, cs, codes, nsweep, rng, per=6):
        sd = rng.integers(1, 2 ** 62, len(codes)).astype(np.uint64)
        r = self.P.map('walkT', [(dict(nsweep=int(nsweep)), dict(fs=fs, cs=cs, codes=codes[a0:b0], seeds=sd[a0:b0])) for a0, b0 in chunks(len(codes), per)], tag=' walkT')
        return np.concatenate([x['codes'] for x in r]), float(sum(x['acc'].sum() for x in r) / max(1, sum(x['att'].sum() for x in r))), float(max(x['drift'].max() for x in r))
    def hpsiT(self, fs, cs, codes, chunk=300):
        r = self.P.map('hpsiT', [({}, dict(fs=fs, cs=cs, codes=codes[a0:b0])) for a0, b0 in chunks(len(codes), chunk)], tag=' hpsiT'); return np.concatenate([x['P'] for x in r]), np.concatenate([x['H'] for x in r])
    def zb(self, f, codes, chunk=512):
        r = self.P.map('zb', [({}, dict(f=f, codes=codes[a0:b0])) for a0, b0 in chunks(len(codes), chunk)], tag=' zb'); return np.concatenate([x['val'] for x in r]), np.concatenate([x['Z'] for x in r])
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
