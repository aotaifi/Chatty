"""STAGE-1 EXTENSION (8x8 round 1, 2026-11-30): --mode {K,P0,E1,E1n,S1} (S1: + --theta, the stored copy s1_8x8_lib.S1Copy of E1) (gfmc_b2.P1Guide), per-block V mixed mean (violated-bond diagonal sum) and E_L histogram/max in block(). Mode K = the unmodified grade_hl.py arm-B guide.
grade_hl.py: HEADLINE (PLAN_pfaffian.md "HEADLINE PROPOSAL") = COPY of grade_p1.py (sha d5c81639) with ONLY build_guide/--net changed: --net B0 = R0's guide (rb8_prod, P1Guide, M1 alpha/E/w), --net B1 = the SAME P1GuideRec on the PP2 of theta_tail (grade_bare.theta_to_pp2, sha cbeecc75), M1 alpha/E/w. Original docstring follows.
grade_p1.py: R0 check of PLAN_pfaffian.md ("M1's p=1 reproduced through the new evaluator"): FN-GFMC with the P1 guide of B_0 = rb8_prod through gfmc_b2.P1Guide
(the branch-2 evaluator, pp2_lemma._one_j; M1's RBMPPGuideG pipeline with the network swapped), alpha, E, w = M1's p=1 constants (gfmc_aug8.m1_consts() = consts.json).
COPY of grade_bare.py (sha in run_info) with ONLY the guide changed: build_guide builds P1GuideRec = P1Guide + last_lb (= 2 Re ln B(x) of the rows of the last rows() call, read only
from the amplitudes P1Guide already computed; no maths, no RNG).  GFMCRec / run_chain / block / readout / CLI unchanged except --net P1.
CLI: python grade_p1.py OUT --net P1 --M 1024 --blocks N --burn b --seed s --X0 file.npy [--maxsec T] [--wchunk 256]   (wchunk = P1Guide chunk)"""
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
EL_EDGES = np.array([-1e9, -3, -2, -1.5, -1.25, -1, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.25, 0.5, 1, 2, 3, 5, 10, 1e9])   # bins of E_L/N (walker local energy d_FN - R per site)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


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
        # ---- stage-1 records (no RNG, no state change): V = d_FN - diag0 = sum over sign-violating bonds |H_xy||g_y/g_x| (the FN diagonal term); V_mixed = mixed estimate sum w V / sum w (walker law guide x phi, NOT phi^2; total, /N for per site); E_L histogram ----
        Vw = self.dFN - g.diag0(self.X); vmix = float(np.sum(w * Vw) / sw)
        elN = self.EL / g.N; hc, _ = np.histogram(elN, EL_EDGES); hw, _ = np.histogram(elN, EL_EDGES, weights=w / sw)
        srt = np.sort(elN)
        rec = dict(V_mixed=vmix, v_max=float(Vw.max()), v_med=float(np.median(Vw)), el_hist_count=hc.tolist(), el_hist_wshare=hw.tolist(), el_max=float(srt[-1]), el_min=float(srt[0]),
                   el_top5=srt[-5:].tolist(), el_med=float(np.median(elN)), el_wmax_at_max=float(w[np.argmax(elN)] / sw))
        # ---- readout (no RNG, no state change) ----
        ws = np.sort(w)[::-1]; wend = np.zeros(ND); np.add.at(wend, self._dec(self.lb), w / sw)
        rd = dict(wmax_share=float(ws[0] / sw), top10_share=float(ws[:10].sum() / sw), tau_dec=(dwell / (M * self.dtau)).tolist(), wend_dec=wend.tolist(),
                  tau_79=float(dwell[[d - DEC0 for d in (-7, -8, -9)]].sum() / (M * self.dtau)), tau_le10=float(dwell[:(-10 - DEC0) + 1].sum() / (M * self.dtau)),
                  wend_79=float(wend[[d - DEC0 for d in (-7, -8, -9)]].sum()), wend_le10=float(wend[:(-10 - DEC0) + 1].sum()),
                  lb_med=float(np.median(self.lb)), lb_min=float(self.lb.min()), **rec)
        idx = sysres(w, self.rng, M)
        self.X = self.X[idx]; self.rate = self.rate[idx]; self.dFN = self.dFN[idx]
        self.R = self.R[idx]; self.EL = self.EL[idx]; self.lb = self.lb[idx]
        return dict(emix=emix, egrow=egrow, ess=ess, elvar=elvar, hops=hops, iters=iters, **rd)


class P1GuideRec(G2.P1Guide):
    """P1Guide + last_lb = 2 Re ln B(x) for the rows of the last rows() call (the GFMC refresh set); amp() output is only stashed."""
    def amp(self, Z, pre=None):
        l, E = super().amp(Z, pre); self._lx = l; return l, E

    def rows(self, X):
        out = super().rows(X); self.last_lb = 2.0 * np.real(self._lx[:X.shape[0]]); return out


def build_guide(net, wchunk, dtype='f64', mode='K', noise=0.0, broken=None, theta=None, s1=None, c0=None, ratios='oneswap', eval_path=None, tswc=32, audit=2, audit_tol=None, precision='f64', guard_sel='target', delta=0.1):
    assert net in ('B0', 'B1'); assert mode == 'K' or net == 'B0', 'modes P0/C0/E1/E1n/S1 freeze the sign of B_0 = rb8_prod = sgn(M1): net B0 only'
    assert mode != 'S1' or (theta is not None or s1 is not None), 'mode S1 needs --theta (the S1 fit theta_last.npy)'
    assert mode != 'C0' or c0 is not None or theta is not None, 'mode C0 needs --theta (reach-0 net parameters) or c0 (object)'
    if mode == 'C0' and c0 is None:
        import exp1_c0_net as C0M; c0 = C0M.C0Net.load(theta)
    import grade_bare as GB
    if net == 'B0':
        p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); assert sha(G8.PROD8) == G8.PROD8_SHA; pj, psha = G8.PROD8, G8.PROD8_SHA
    else:
        p0 = GB.theta_to_pp2(); pj, psha = GB.THETA_TAIL, GB.THETA_TAIL_SHA         # asserts the sha cbeecc75
    al, E, w = G8.m1_consts()
    inf = dict(net=net, mode=mode, noise=noise, delta=(delta if mode == 'F' else None), ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, precision=precision, guard_sel=guard_sel, params=pj, params_sha256=psha, alpha=al, E=E, w=[w.real, w.imag], consts=G8.M1CONSTS, consts_sha256=sha(G8.M1CONSTS))
    if mode in G2.EB_MODES: inf.update(ej_c=G2.EB_MODES[mode], ej_f0=G2.EJ_F0, ej_EP=G2.EJ_EP)
    if mode in G2.EJ_MODES: inf.update(ej_c=G2.EJ_MODES[mode], ej_f0=G2.EJ_F0, ej_EP=G2.EJ_EP)
    if mode == 'C0': inf.update(theta=theta, theta_sha256=(sha(theta) if theta else None), c0_arch=getattr(c0, 'ARCH', 'object'))
    if mode == 'S1' and theta is not None: inf.update(theta=theta, theta_sha256=sha(theta), theta_md5=hashlib.md5(open(theta, 'rb').read()).hexdigest())
    return P1GuideRec(p0, al, E, w, chunk=wchunk, dtype=dtype, mode=mode, noise=noise, broken=broken, s1_theta=theta, s1=s1, c0=c0, s1_consts=G8.M1CONSTS if mode == 'S1' else None, ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, precision=precision, guard_sel=guard_sel, delta=delta), inf


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--net', required=True, choices=['B0', 'B1']); ap.add_argument('--M', type=int, default=1024); ap.add_argument('--dtau', type=float, default=0.1)
    ap.add_argument('--blocks', type=int, default=100); ap.add_argument('--burn', type=int, default=0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--X0', required=True)
    ap.add_argument('--maxsec', type=float, default=1e18); ap.add_argument('--wchunk', type=int, default=128)
    ap.add_argument('--mode', default='K', choices=['K', 'P0', 'C0', 'E1', 'E1n', 'S1', 'F', 'SN'] + list(G2.EJ_MODES) + list(G2.EB_MODES)); ap.add_argument('--noise', type=float, default=0.0); ap.add_argument('--delta', type=float, default=0.1, help="mode F: psi = sgn(M1)|B_0| max(|u|, delta) (default 0.1; 0 = E1, large = P0); ignored by the other modes")
    ap.add_argument('--ratios', default='oneswap', choices=['oneswap', 'twoswap'], help="endpoint amplitudes: 'oneswap' (default, 1 + n_anti lemma evaluations per walker) or 'twoswap' (one two-swap lemma pass at x; modes K/E1/E1n/S1; P0 unaffected)")
    ap.add_argument('--eval_path', default=None, choices=[None, 'old', 'pack', 'dedup'], help='--ratios twoswap: pp2_lemma evaluation path (default pp2_lemma.DEFAULT_PATH)'); ap.add_argument('--tswc', type=int, default=32, help='--ratios twoswap: walkers per two-swap lemma chunk')
    ap.add_argument('--audit', type=int, default=2, help='--ratios twoswap: endpoints per walker re-evaluated on the one-swap lemma as a guard (0 = off)'); ap.add_argument('--audit_tol', type=float, default=None, help='walker redone on the one-swap path if an audited endpoint row misses by more than this (relative); default 1e-11 (f64) / 1e-6 (--precision f32)')
    ap.add_argument('--precision', default='f64', choices=['f64', 'f32'], help="'f32': the two-swap lemma pass in float32 behind the f64 guard (--audit k endpoints + x per walker); needs --ratios twoswap, --eval_path dedup|pack, NVIDIA_TF32_OVERRIDE=0, JAX_DEFAULT_MATMUL_PRECISION=highest")
    ap.add_argument('--guard_sel', default='target', choices=['target', 'maxr1', 'random'], help='--precision f32: which endpoints the guard re-evaluates (target = smallest |r1| + largest cancellation)')
    ap.add_argument('--theta', default=None, help='mode S1: theta_last.npy of the S1 fit (s1_8x8_lib.S1Copy); mode C0: the reach-0 net parameters (exp1_c0_net.C0Net, npz/npy)')
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv); os.makedirs(a.out, exist_ok=True); prog = os.path.join(a.out, 'progress.txt')

    def P(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(prog, 'a').write(line + '\n')
    import jax
    if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('grade_bare: no CUDA device (%s); set G8_ALLOW_CPU=1 for CPU' % jax.devices()[0])
    G8.patch_timers(); g, info = build_guide(a.net, a.wchunk, mode=a.mode, noise=a.noise, theta=a.theta, ratios=a.ratios, eval_path=a.eval_path, tswc=a.tswc, audit=a.audit, audit_tol=a.audit_tol, precision=a.precision, guard_sel=a.guard_sel, delta=a.delta)
    info.update(sys=8, arm='p1_guide_' + a.net + ('' if a.mode == 'K' else '_' + a.mode), p=1, M=a.M, dtau=a.dtau, seed=a.seed, wchunk=a.wchunk, burn=a.burn, MED=MED, X0=a.X0, X0_sha256=sha(a.X0),
                label='HEADLINE (PLAN_pfaffian.md): B_k + p=1, M1 alpha/E/w', device=str(jax.devices()[0]), jax=jax.__version__,
                code_sha256={f: sha(os.path.join(HERE, f)) for f in ('grade_hl.py', 'grade_bare.py', 'gfmc_b2.py', 'gfmc_aug8.py', 'gfmc_aug.py', 'pp2_lemma.py') + (('s1_8x8_lib.py', 's1_weights.py') if a.mode == 'S1' else ('exp1_c0_net.py',) if a.mode == 'C0' else ())},
                gfmc_fn_lib_sha256=sha(sys.modules['gfmc_fn_lib'].__file__))
    X0 = np.load(a.X0).astype(np.int8)[:a.M]; assert X0.shape == (a.M, 64), X0.shape
    G8.GFMC = GFMCRec                                       # run_chain(...) builds its walker object from this name
    P(f'guide {info["net"]} mode {a.mode} noise {a.noise} P1Guide({"rb8_prod" if a.net == "B0" else "theta_tail"}, alpha {info["alpha"]:.10f} E {info["E"]:.9f} w {info["w"][0]:.3f}) M {a.M} dtau {a.dtau} seed {a.seed} wchunk {a.wchunk} device {info["device"]} params {info["params_sha256"][:12]} X0 {info["X0_sha256"][:12]}')
    return G8.run_chain(g, X0, a.out, a, info, P)


if __name__ == '__main__':
    main()
