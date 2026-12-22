"""rs_core.py: accumulators and the cross-fitted estimator T(lambda) = g_A^T (S_C + lambda)^-1 g_B / sigma2 (design docs/designs/2026-12-22_reachable_share.md).
Conventions = production SR (experiments/rbmpp_6x6/rbmpp_train.py sr_solve): real parameters, O = dlog psi (complex allowed), Om = O - mean O, Ec = E_L - mean E_L,
S = Re(Om^H Om)/n, g = Re(Om^H Ec)/n.  For complex O this equals the sum over the two channels (Re, Im) of real covariances, which is how it is accumulated here.
Weighted rows (weights w, normalised by sum w) serve the reweighted P1 rows (w = 1 for P2, K1).
Per set only sufficient statistics are kept: sums of w, w O, w E, w O E, w E^2 per channel; eps permuted among rows inside each chunk (nperm independent permutations, tails kept, signal removed);
SW = sum w Om (Om . dirs) for planted directions; for C sets the full S."""
import numpy as np


class SetStats:
    def __init__(self, P, nperm=2, dirs=None, keepS=False, seed=0):
        self.P = P; self.nperm = nperm; self.dirs = dirs; self.keepS = keepS; self.rng = np.random.default_rng(seed)
        self.n = 0; self.sw = 0.0; self.sw2 = 0.0; self.wmax = 0.0
        self.ch = {}   # per channel: dict(sO, sE, sE2, sOE, sOEp (nperm,P), sOO, sOD, sOOd)

    def _chan(self, c):
        if c not in self.ch:
            P = self.P; d = dict(sO=np.zeros(P), sE=0.0, sE2=0.0, sOE=np.zeros(P), sOEp=np.zeros((self.nperm, P)), sEp=np.zeros(self.nperm))
            if self.keepS: d['sOO'] = np.zeros((P, P))
            if self.dirs is not None: d['sOD'] = np.zeros((P, self.dirs.shape[1])); d['sDO'] = np.zeros(self.dirs.shape[1])
            self.ch[c] = d
        return self.ch[c]

    def add(self, O, El, w=None):
        m = O.shape[0]; w = np.ones(m) if w is None else np.asarray(w, float)
        self.n += m; self.sw += w.sum(); self.sw2 += (w ** 2).sum(); self.wmax = max(self.wmax, float(w.max()))
        chans = [(O.real, El.real), (O.imag, El.imag)] if np.iscomplexobj(O) else [(O, El)]
        perms = [self.rng.permutation(m) for _ in range(self.nperm)]
        for c, (Oc, Ec) in enumerate(chans):
            d = self._chan(c); Oc = np.ascontiguousarray(Oc, dtype=np.float64); Ec = np.asarray(Ec, np.float64); wO = w[:, None] * Oc
            d['sO'] += wO.sum(0); d['sE'] += float((w * Ec).sum()); d['sE2'] += float((w * Ec * Ec).sum()); d['sOE'] += wO.T @ Ec
            for k, pm in enumerate(perms): d['sOEp'][k] += wO.T @ Ec[pm]; d['sEp'][k] += float((w * Ec[pm]).sum())
            if self.keepS: d['sOO'] += wO.T @ Oc
            if self.dirs is not None:
                OD = Oc[:, :self.dirs.shape[0]] @ self.dirs; d['sOD'] += wO.T @ OD; d['sDO'] += (w[:, None] * OD).sum(0)

    def finish(self):
        """centred statistics: g (P), gp (nperm,P), var, S (P,P) or None, SD = S @ dirs (P,k), sdd = dirs^T S dirs diag"""
        sw = self.sw; g = 0; gp = 0; var = 0; S = 0 if self.keepS else None; SD = 0 if self.dirs is not None else None
        for d in self.ch.values():
            mO = d['sO'] / sw; mE = d['sE'] / sw
            g = g + d['sOE'] / sw - mO * mE
            gp = gp + d['sOEp'] / sw - mO[None] * (d['sEp'] / sw)[:, None]      # permuted eps has the same mean in expectation; use own mean
            var = var + d['sE2'] / sw - mE ** 2
            if self.keepS: S = S + d['sOO'] / sw - np.outer(mO, mO)
            if self.dirs is not None: SD = SD + d['sOD'] / sw - np.outer(mO, d['sDO'] / sw)
        return dict(n=self.n, ess=self.sw ** 2 / self.sw2, wmax_norm=self.wmax / sw, g=g, gp=gp, var=var, S=S, SD=SD)


def sandwich(gA, gB, S, lams, var):
    """T(lambda) = gA^T (S + lambda)^-1 gB / var for each lambda (absolute units), by one eigendecomposition of S."""
    ev, U = np.linalg.eigh(S); a = U.T @ gA; b = U.T @ gB
    return np.array([np.sum(a * b / (ev + l)) / var for l in lams]), ev


def sandwich_pinv(gA, gB, S, var, rcond):
    ev, U = np.linalg.eigh(S); a = U.T @ gA; b = U.T @ gB; keep = ev > rcond * ev.max()
    return float(np.sum(a[keep] * b[keep] / ev[keep]) / var), int((~keep).sum())
