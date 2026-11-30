"""grade_bare.py: bare c = 0 FN grade of the 8x8 R1 network B_1 (and of B_0 = rb8_prod through the same code).  OUTSIDE REGISTRATION (PLAN_pfaffian.md "R1 outlier diagnosis").
DRIVER ONLY.  Frozen code imported unchanged: gfmc_b2.BareM1Sign (guide sgn(M1)|B|, c = 0, convention 'abs'), gfmc_aug8.run_chain (block loop, jsonl, timers),
m1_code/gfmc_fn_lib.GFMC (walker dynamics).  New here: (1) the network builder (theta_tail.npy -> pp2_lemma.PP2, sha pinned); (2) GuideRec = BareM1Sign that keeps 2 Re ln B(x) of the
rows it was asked for; (3) GFMCRec = GFMC with block() copied line for line (same RNG calls, same estimators) plus the concentration readout per block:
  wmax_share, top10_share      max / top-10 single-walker share of the block's weights w = exp(logw - max) (the weights E_mix is averaged with)
  tau_dec[k]                   share of the block's walker-tau (M dtau) spent at configurations with decade d = floor((2 Re lnB - MED) / ln 10) = DEC0 + k, MED = -67.03209121446969
  tau_79, tau_le10             share of walker-tau in decades -7..-9 and in decades <= -10
  wend_dec[k], wend_79         the same decade histogram of the END-of-block configurations weighted by w (where E_mix's weight sits)
The recorder's block() is checked to be bit-identical to GFMC.block (selftest).
CLI: python grade_bare.py OUT --net {B0,B1} --M 1024 --blocks N --burn b --seed s --X0 file.npy [--maxsec T] [--wchunk 128]"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_aug8 as G8                                   # imports gfmc_aug (puts the M1 walker code on sys.path)
import gfmc_b2 as G2
from gfmc_fn_lib import GFMC, sysres
import pp2_lemma as PL

LN10 = math.log(10.0)
MED = -67.03209121446969                                 # decades8 beta-1 median of 2 lnB (b2_prep.MED_SIZING)
DEC0, DEC1 = -16, 5                                      # histogram range of decades (clipped)
ND = DEC1 - DEC0 + 1
THETA_TAIL = os.environ.get('GB_THETA', '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/r1/fit/round_1/theta_tail.npy')
THETA_TAIL_SHA = 'cbeecc755dfeb364d5aac7a2086703882a45333663b0fc77d234324ab4da3bee'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def unpack8(th, N=64, M=16):
    """pool_fit.unpack8 (same layout): theta -> f1, b, W, f2, lam (complex)."""
    th = np.asarray(th); c = lambda a, b: a + 1j * b; n2 = N * N
    f1 = c(th[:n2], th[n2:2 * n2]).reshape(N, N); o = 2 * n2
    b = c(th[o:o + M], th[o + M:o + 2 * M]); o += 2 * M
    W = c(th[o:o + N * M], th[o + N * M:o + 2 * N * M]).reshape(N, M); o += 2 * N * M
    f2 = c(th[o:o + n2], th[o + n2:o + 2 * n2]).reshape(N, N); o += 2 * n2
    return f1, b, W, f2, c(th[o], th[o + 1])


def theta_to_pp2(path=THETA_TAIL):
    assert sha(path) == THETA_TAIL_SHA, 'theta_tail sha mismatch'
    f1, b, W, f2, lam = unpack8(np.load(path))
    return PL.PP2(f1, f2, lam, b, W, L=8, proj='translations', rbm='inner')


class GuideRec(G2.BareM1Sign):
    """BareM1Sign + keeps last_lb = 2 Re ln B(x) for the rows of the last rows() call (the GFMC refresh set)."""
    def ratios(self, X):
        out = super().ratios(X); self.last_lb = 2.0 * np.real(np.asarray(out[0])); return out


class GFMCRec(GFMC):
    """GFMC with block() copied from m1_code/gfmc_fn_lib.py (md5-pinned by sha in run_info) + the concentration readout; recorder only reads state."""
    def refresh(self, idx):
        super().refresh(idx)
        if not hasattr(self, 'lb'): self.lb = np.zeros(self.M)
        if idx.size: self.lb[idx] = self.g.last_lb

    def _dec(self, lb):
        return np.clip(np.floor((lb - MED) / LN10).astype(np.int64), DEC0, DEC1) - DEC0

    def block(self):
        M, g = self.M, self.g
        rem = np.full(M, self.dtau); logw = np.zeros(M)
        act = np.arange(M); hops = 0; iters = 0; dwell = np.zeros(ND)
        while act.size:
            with np.errstate(divide='ignore'):
                t = self.rng.exponential(1.0, act.size) / self.R[act]
            stay = t >= rem[act]
            fin = act[stay]; logw[fin] -= rem[fin] * self.EL[fin]
            np.add.at(dwell, self._dec(self.lb[fin]), rem[fin])
            mv = act[~stay]; tm = t[~stay]
            logw[mv] -= tm * self.EL[mv]; rem[mv] -= tm
            np.add.at(dwell, self._dec(self.lb[mv]), tm)
            if mv.size:
                cum = np.cumsum(self.rate[mv], 1)
                u = self.rng.random(mv.size) * cum[:, -1]
                k = (cum <= u[:, None]).sum(1)
                k = np.minimum(k, g.NB - 1)
                bad = self.rate[mv, k] <= 0
                if bad.any():
                    k[bad] = np.argmax(self.rate[mv[bad]], 1)
                i, j = g.BI[k], g.BJ[k]
                xi = self.X[mv, i].copy(); self.X[mv, i] = self.X[mv, j]; self.X[mv, j] = xi
                self.refresh(mv)
                hops += mv.size
            act = mv; iters += 1
        mx = logw.max(); w = np.exp(logw - mx)
        sw = w.sum()
        emix = float(np.sum(w * self.EL) / sw)
        egrow = float(-(mx + np.log(sw / M)) / self.dtau)
        ess = float(sw * sw / np.sum(w * w))
        elvar = float(np.sum(w * (self.EL - emix) ** 2) / sw)
        # ---- readout (no RNG, no state change) ----
        ws = np.sort(w)[::-1]; wend = np.zeros(ND); np.add.at(wend, self._dec(self.lb), w / sw)
        rd = dict(wmax_share=float(ws[0] / sw), top10_share=float(ws[:10].sum() / sw), tau_dec=(dwell / (M * self.dtau)).tolist(), wend_dec=wend.tolist(),
                  tau_79=float(dwell[[d - DEC0 for d in (-7, -8, -9)]].sum() / (M * self.dtau)), tau_le10=float(dwell[:(-10 - DEC0) + 1].sum() / (M * self.dtau)),
                  wend_79=float(wend[[d - DEC0 for d in (-7, -8, -9)]].sum()), wend_le10=float(wend[:(-10 - DEC0) + 1].sum()),
                  lb_med=float(np.median(self.lb)), lb_min=float(self.lb.min()))
        idx = sysres(w, self.rng, M)
        self.X = self.X[idx]; self.rate = self.rate[idx]; self.dFN = self.dFN[idx]
        self.R = self.R[idx]; self.EL = self.EL[idx]; self.lb = self.lb[idx]
        return dict(emix=emix, egrow=egrow, ess=ess, elvar=elvar, hops=hops, iters=iters, **rd)


def build_guide(net, wchunk, dtype='f64'):
    p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); assert sha(G8.PROD8) == G8.PROD8_SHA
    w = G8.m1_consts()[2]
    if net == 'B0': return GuideRec(p0, w, convention='abs', walker_chunk=wchunk, dtype=dtype), dict(net='B0', params=G8.PROD8, params_sha256=G8.PROD8_SHA)
    p1 = theta_to_pp2()
    return GuideRec(p1, w, sign_params=p0, convention='abs', walker_chunk=wchunk, dtype=dtype), dict(net='B1', params=THETA_TAIL, params_sha256=THETA_TAIL_SHA, sign_params=G8.PROD8,
                                                                                                    sign_params_sha256=G8.PROD8_SHA)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--net', required=True, choices=['B0', 'B1']); ap.add_argument('--M', type=int, default=1024); ap.add_argument('--dtau', type=float, default=0.1)
    ap.add_argument('--blocks', type=int, default=100); ap.add_argument('--burn', type=int, default=0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--X0', required=True)
    ap.add_argument('--maxsec', type=float, default=1e18); ap.add_argument('--wchunk', type=int, default=128)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv); os.makedirs(a.out, exist_ok=True); prog = os.path.join(a.out, 'progress.txt')

    def P(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(prog, 'a').write(line + '\n')
    import jax
    if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('grade_bare: no CUDA device (%s); set G8_ALLOW_CPU=1 for CPU' % jax.devices()[0])
    G8.patch_timers(); g, info = build_guide(a.net, a.wchunk)
    info.update(sys=8, arm='bare_m1sign', c=0.0, convention='abs', M=a.M, dtau=a.dtau, seed=a.seed, wchunk=a.wchunk, burn=a.burn, MED=MED, X0=a.X0, X0_sha256=sha(a.X0),
                label='OUTSIDE REGISTRATION (R1 loss mean did not beat B_0)', device=str(jax.devices()[0]), jax=jax.__version__,
                code_sha256={f: sha(os.path.join(HERE, f)) for f in ('grade_bare.py', 'gfmc_b2.py', 'gfmc_aug8.py', 'gfmc_aug.py', 'pp2_lemma.py')},
                gfmc_fn_lib_sha256=sha(sys.modules['gfmc_fn_lib'].__file__))
    X0 = np.load(a.X0).astype(np.int8)[:a.M]; assert X0.shape == (a.M, 64), X0.shape
    G8.GFMC = GFMCRec                                       # run_chain(...) builds its walker object from this name
    P(f'guide {info["net"]} bare sgn(M1)|B| c 0 M {a.M} dtau {a.dtau} seed {a.seed} wchunk {a.wchunk} device {info["device"]} params {info["params_sha256"][:12]} X0 {info["X0_sha256"][:12]}')
    return G8.run_chain(g, X0, a.out, a, info, P)


if __name__ == '__main__':
    main()
