#!/usr/bin/env python3
"""ws8_chain.py <s3_grade.py arguments>: one FN-grade chain of the stored state (s3_grade kind P0 = sgn(phi)|phi|, the BARE stored state as guide, no Lanczos step) with a file-driven stop.
Code = the pp8_pure stage A snapshot (env WS_SNAP = .../code_snap, s3_grade faa06cf0 etc., unchanged); only the run loop's wall check is wrapped so that
the existence of $WS_STOPFILE after a block ends the chain (it finishes the block and writes its normal outputs)."""
import os, sys
SNAP = os.environ['WS_SNAP']; sys.path.insert(0, os.path.join(SNAP, 'ansatz')); os.environ.setdefault('GFMC_M1_CODE', os.path.join(SNAP, 'm1')); sys.path.insert(1, os.environ['GFMC_M1_CODE'])
import gfmc_aug8 as G8
import s3_grade as G


class StopOrWall:
    def __init__(self, wall): self.wall = float(wall)
    def __float__(self): return self.wall
    def __lt__(self, x): return bool(x > self.wall or os.path.exists(os.environ.get('WS_STOPFILE', '/nonexistent/none')))
    def __gt__(self, x): return not self.__lt__(x)


import numpy as np
import s3_lib as L


class FJFactor:
    """MAIN-arm factor e^{add} - 1 = d (TGuide t = 1 + d), add = c sign(f_J) min(|f_J|, f0) (node -69 where no kept bond), f_J = ln SK - ln(H_xx + VA - EP) from the one-swap ratios
    R of B_0 at the row z (x and every endpoint y_b come through the same amp() call) and the signs of Re[w e^{i Im L} R_b]: kept bond = sign change.  Same arithmetic as ws8lib.add_of."""
    needs_inputs = False
    def __init__(self, base, c, EP, f0): self.b = base; self.c = float(c); self.EP = float(EP); self.f0 = float(f0)
    def __call__(self, Z, Lg, R, inp):
        b = self.b; ph = b.w * np.exp(1j * np.imag(Lg)); rr = np.real(ph[:, None] * np.asarray(R)) / np.real(ph)[:, None]
        hw = b.HW[None, :]; anti = Z[:, b.BI] != Z[:, b.BJ]; kept = anti & (rr < 0); other = anti & (rr > 0)
        SK = np.sum(np.where(kept, hw * np.abs(rr), 0.0), 1); VA = np.sum(np.where(other, hw * rr, 0.0), 1)
        hxx = 0.25 * np.sum(b.JB[None, :] * Z[:, b.BI] * Z[:, b.BJ], 1)
        with np.errstate(divide='ignore', invalid='ignore'): fj = np.log(SK) - np.log(hxx + VA - self.EP)
        add = np.where(np.isfinite(fj), self.c * np.sign(fj) * np.minimum(np.abs(fj), self.f0), -69.0)
        return np.exp(add) - 1.0


_mk = L.make_guide
def make_guide(kind, base, *a, **k):
    if kind == 'T' and os.environ.get('WS_C') is not None and not k.get('dfuncs'):
        k['dfuncs'] = [FJFactor(base, float(os.environ['WS_C']), float(os.environ['WS_EP']), float(os.environ.get('WS_F0', '1.22')))]
    return _mk(kind, base, *a, **k)
L.make_guide = make_guide
_orig = G8.run_chain
def run_chain(g, X0, out, a, info, P):
    a.maxsec = StopOrWall(a.maxsec); return _orig(g, X0, out, a, info, P)
G8.run_chain = run_chain
if __name__ == '__main__':
    G.main()
