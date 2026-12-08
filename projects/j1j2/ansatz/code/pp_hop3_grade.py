"""pp_hop3_grade.py OUT --pp PP_NPZ --consts CONSTS --X0 X0.npy [--c1 C1 --c2 C2 --p0 P0 --E E | --round2 a1,E1,a2,E2] [--M 256 --blocks N --burn b --seed s --maxsec T --wchunk 64 --zchunk 2048]
FN grade of the TWO-HOP guide of a pure pair product (mode 'Q2'):  G = Re[ w psi (p0 + c1 (H - E) + c2 (H - E)^2) psi ]   (pp_hop3: psi up to three exchanges, f64).
Defaults: p0 = 1, c1 = alpha, c2 = 0, E = consts E (= mode X1 of s3_grade, known case 4); --round2 a1,E1,a2,E2 sets (p0, c1, c2, E) = pp_hop3.round2_coeffs (E = E1).
Same walker code and records as s3_grade.py (gfmc_aug8.run_chain with grade_hl.GFMCRec; E_mix.npy, blocks.npz, result.json, walkers.npy, COST line in progress.txt)."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if not os.environ.get('GFMC_M1_CODE'): os.environ['GFMC_M1_CODE'] = os.path.join(HERE, 'm1')
sys.path.insert(1, os.environ['GFMC_M1_CODE'])
import pp_hop3 as H3
from gfmc_fn_lib import GuideBase


class PPHop3Guide(GuideBase):
    """FN guide G = Re[w psi (p0 + c1 (H - E) + c2 (H - E)^2) psi] of a pure pair product (pp_hop3.hop3).
    rows(X) -> (rate (B, NB), d_FN (B,)) through GuideBase.finish (the walker's FN split); last_lb = 2 ln|psi(x)|; misses = lookup misses (must stay 0)."""
    def __init__(self, f, p0=1.0, c1=0.0, c2=0.0, E=0.0, w=1.0, wchunk=(64, 16, 4), zchunk=2048, dA=None, broken=None):
        self.f = np.asarray(f); self.L = int(round(np.sqrt(self.f.shape[0]))); self.lat = H3.Lat(self.L)
        self.N = self.lat.N; self.NB = self.lat.NB; self.BI = self.lat.BI; self.BJ = self.lat.BJ; self.JB = self.lat.JB
        self.p0, self.c1, self.c2, self.E, self.w = float(p0), float(c1), float(c2), float(E), complex(w)
        self.wchunk = wchunk; self.zchunk = zchunk; self.dA = dA; self.broken = broken
        self.n_rows = 0; self.n_calls = 0; self.misses = 0; self.sec = 0.0; self.min_abs_gx = np.inf; self.n1max = 0; self.n2max = 0; self.last_lb = None

    def rows(self, X):
        X = np.asarray(X); B = len(X); self.n_calls += 1; self.n_rows += B; t0 = time.time()
        self.dA_seen = max(getattr(self, 'dA_seen', 0), H3.dmax_of(self.lat, X)); dA = self.dA or self.dA_seen   # padded bond count only grows: few compiles
        h = H3.hop3(self.f, X, dA=dA, zchunk=self.zchunk, wchunk=self.wchunk, broken=self.broken)
        self.misses += int(h['misses'].sum()); self.n1max = max(self.n1max, int(h['n1'].max())); self.n2max = max(self.n2max, int(h['n2'].max()))
        if self.misses and self.broken is None: raise RuntimeError(f'PPHop3Guide: {self.misses} endpoint lookups missed')
        gx, rat = H3.guide_from_hop3(h, self.p0, self.c1, self.c2, self.E, self.w)
        self.min_abs_gx = min(self.min_abs_gx, float(np.abs(gx).min()))
        anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
        full = np.zeros((B, self.NB)); rr_idx = np.nonzero(h['Am']); full[rr_idx[0], h['Aidx'][rr_idx]] = rat[rr_idx]
        rr = full[wi, bi]
        if not np.all(np.isfinite(rr)): raise FloatingPointError('PPHop3Guide: non-finite ratio (G(x) = 0?)')
        self.last_lb = 2.0 * h['lab']; self.sec += time.time() - t0
        return self.finish(X, anti, wi, bi, rr)

    def stats(self):
        return dict(dA_seen=getattr(self, 'dA_seen', None), n_rows=self.n_rows, n_calls=self.n_calls, misses=self.misses, sec=self.sec, min_abs_gx=self.min_abs_gx, n1max=self.n1max, n2max=self.n2max,
                    cap1_overflow_chunks=H3.STATS['cap1_overflow_chunks'], p0=self.p0, c1=self.c1, c2=self.c2, E=self.E, w=[self.w.real, self.w.imag])


def main(argv=None):
    import hashlib
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pp', required=True); ap.add_argument('--consts', required=True); ap.add_argument('--X0', required=True)
    ap.add_argument('--c1', type=float, default=None); ap.add_argument('--c2', type=float, default=0.0); ap.add_argument('--p0', type=float, default=1.0); ap.add_argument('--E', type=float, default=None)
    ap.add_argument('--round2', default=None); ap.add_argument('--M', type=int, default=256); ap.add_argument('--dtau', type=float, default=0.1); ap.add_argument('--blocks', type=int, default=100)
    ap.add_argument('--burn', type=int, default=0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--maxsec', type=float, default=1e18)
    ap.add_argument('--wchunk', default='64,16,4'); ap.add_argument('--zchunk', type=int, default=2048)
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True); prog = os.path.join(a.out, 'progress.txt'); T_WALL = time.time()

    def P(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(prog, 'a').write(line + '\n')
    import jax
    if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('pp_hop3_grade: no CUDA device; set G8_ALLOW_CPU=1 for CPU')
    import gfmc_aug8 as G8, grade_hl as Hl, s3_grade as S3G, s3_lib as S3L
    c = json.load(open(a.consts)); alpha = float(c['alpha']); Ec = float(c['E']); w = complex(*c['w'])
    if a.round2:
        a1, E1, a2, E2 = map(float, a.round2.split(',')); p0, c1, c2, E = H3.round2_coeffs(a1, E1, a2, E2)
    else:
        p0, c1, c2, E = a.p0, (alpha if a.c1 is None else a.c1), a.c2, (Ec if a.E is None else a.E)
    f, L = H3.load_pp(a.pp); g = PPHop3Guide(f, p0, c1, c2, E, w, wchunk=tuple(int(q) for q in a.wchunk.split(',')), zchunk=a.zchunk)
    info = dict(kind='Q2', pp=os.path.abspath(a.pp), pp_sha256=sha(a.pp), consts=os.path.abspath(a.consts), consts_sha256=sha(a.consts), p0=p0, c1=c1, c2=c2, E=E, w=[w.real, w.imag],
                round2=a.round2, sys=L, arm='hop3_Q2', M=a.M, dtau=a.dtau, seed=a.seed, burn=a.burn, X0=a.X0, X0_sha256=sha(a.X0), device=str(jax.devices()[0]), jax=jax.__version__,
                device_line=S3L.device_line(), code_sha256={q: sha(os.path.join(HERE, q)) for q in ('pp_hop3.py', 'pp_hop3_grade.py', 'grade_hl.py', 'gfmc_aug8.py', 's3_grade.py')})
    X0 = np.load(a.X0).astype(np.int8)[:a.M]; assert X0.shape == (a.M, L * L), X0.shape
    S3G.ST['mm'] = np.lib.format.open_memmap(os.path.join(a.out, 'walkers.npy'), mode='w+', dtype=np.int8, shape=(a.burn + a.blocks, a.M, L * L)); S3G.ST['k'] = 0
    G8.GFMC = S3G.GFMCSave; G8.patch_timers()
    P(f'guide Q2 pp {info["pp_sha256"][:12]} p0 {p0:.10g} c1 {c1:.10g} c2 {c2:.10g} E {E:.9f} w {w} M {a.M} seed {a.seed} {info["device_line"]}')
    res = G8.run_chain(g, X0, a.out, a, info, P)
    nb = res['nblocks']; P(f'WALKERS saved {S3G.ST["k"]} block-end configurations x {a.M} -> walkers.npy')
    P(f'GUIDE_STATS {json.dumps(g.stats(), default=float)}')
    P(f'COST stage grade kind Q2 wall_s {time.time() - T_WALL:.0f} blocks {nb} s_per_block {(time.time() - T_WALL) / max(1, nb):.2f} {info["device_line"]}')
    return res


if __name__ == '__main__':
    main()
