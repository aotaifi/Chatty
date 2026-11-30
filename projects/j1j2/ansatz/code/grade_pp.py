"""grade_pp.py: S1_PP grade arm (8x8 round 1; STORAGE_PROBLEM.md 'PAIR-PRODUCT SUM AT 8x8 ... ARM REGISTERED').  NEW FILE: grade_hl.py, grade_bare.py, gfmc_b2.py are only imported.
Guide  G = sgn(M1) |B_theta|,  B_theta = P_M1 + lam P_new (+ shared RBM) = pool_fit's pp8 theta (18466 numbers, proj 'translations'),  sgn(M1) = sgn Re[w B_s], B_s = rb8_prod (frozen),  c = 0.
  = gfmc_b2.BareM1Sign(convention 'abs', sign_params = rb8_prod) with the amplitude network taken from --theta (grade_bare.GuideRec keeps 2 Re ln B(x) for the decade histograms).
  Walker = grade_hl.GFMCRec (stage-1 recorder: V_mixed, E_L histogram, per-block records), dynamics unchanged.  Same constants / run_chain / X0 convention as grade_hl --mode P0.
KNOWN CASE: lam = 0 in theta  =>  B_theta = P_M1 and this guide has the SAME ratios as grade_hl --mode P0 (gfmc_b2.P1Guide mode 'P0'): see pp_lam0_check.py.
CLI: python grade_pp.py OUT --theta THETA.npy [--theta_sha SHA] --M 1024 --blocks N --burn b --seed s --X0 file.npy [--maxsec T] [--wchunk 128] [--dtau 0.1]"""
import argparse, hashlib, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_aug8 as G8                                   # imports gfmc_aug (puts the M1 walker code on sys.path)
import gfmc_b2 as G2
import grade_bare as GB
import grade_hl as GH
import pp2_lemma as PL

sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def theta_to_pp2(path, theta_sha=None, proj='translations', M=16):
    """pool_fit theta8 file -> pp2_lemma.PP2 (same layout as grade_bare.unpack8); sha checked when given."""
    if theta_sha: assert sha(path).startswith(theta_sha), 'theta sha mismatch'
    th = np.load(path); assert th.dtype == np.float64 and th.size == 18466, (th.dtype, th.shape)
    f1, b, W, f2, lam = GB.unpack8(th, 64, M)
    return PL.PP2(f1, f2, lam, b, W, L=8, proj=proj, rbm='inner'), complex(lam)


def build_guide(theta, theta_sha, wchunk, dtype='f64', proj='translations', broken=None):
    p0 = PL.PP2.from_rbmpp_npz(G8.PROD8); assert sha(G8.PROD8) == G8.PROD8_SHA
    w = G8.m1_consts()[2]; p1, lam = theta_to_pp2(theta, theta_sha, proj)
    g = GB.GuideRec(p1, w, sign_params=p0, convention='abs', walker_chunk=wchunk, dtype=dtype, broken=broken)
    return g, dict(net='S1_PP', theta=theta, theta_sha256=sha(theta), lam=[lam.real, lam.imag], proj=proj, sign_params=G8.PROD8, sign_params_sha256=G8.PROD8_SHA,
                   consts=G8.M1CONSTS, consts_sha256=sha(G8.M1CONSTS))


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--theta', required=True); ap.add_argument('--theta_sha', default=''); ap.add_argument('--proj', default='translations')
    ap.add_argument('--M', type=int, default=1024); ap.add_argument('--dtau', type=float, default=0.1)
    ap.add_argument('--blocks', type=int, default=100); ap.add_argument('--burn', type=int, default=0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--X0', required=True)
    ap.add_argument('--maxsec', type=float, default=1e18); ap.add_argument('--wchunk', type=int, default=128)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv); os.makedirs(a.out, exist_ok=True); prog = os.path.join(a.out, 'progress.txt')

    def P(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(prog, 'a').write(line + '\n')
    import jax
    if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('grade_pp: no CUDA device (%s); set G8_ALLOW_CPU=1 for CPU' % jax.devices()[0])
    G8.patch_timers(); g, info = build_guide(a.theta, a.theta_sha, a.wchunk, proj=a.proj)
    info.update(sys=8, arm='s1_pp', c=0.0, convention='abs', M=a.M, dtau=a.dtau, seed=a.seed, wchunk=a.wchunk, burn=a.burn, MED=GH.MED, X0=a.X0, X0_sha256=sha(a.X0),
                label='S1_PP: sgn(M1)|P_M1 + lam P_new| fitted to the exact c1-only target (STORAGE_PROBLEM.md)', device=str(jax.devices()[0]), jax=jax.__version__,
                code_sha256={f: sha(os.path.join(HERE, f)) for f in ('grade_pp.py', 'grade_hl.py', 'grade_bare.py', 'gfmc_b2.py', 'gfmc_aug8.py', 'gfmc_aug.py', 'pp2_lemma.py')},
                gfmc_fn_lib_sha256=sha(sys.modules['gfmc_fn_lib'].__file__))
    X0 = np.load(a.X0).astype(np.int8)[:a.M]; assert X0.shape == (a.M, 64), X0.shape
    G8.GFMC = GH.GFMCRec                                    # run_chain(...) builds its walker object from this name (stage-1 recorder)
    P(f'guide S1_PP sgn(M1)|B_theta| c 0, lam {info["lam"][0]:.6g}{info["lam"][1]:+.3g}j theta {info["theta_sha256"][:12]} M {a.M} dtau {a.dtau} seed {a.seed} wchunk {a.wchunk} device {info["device"]} X0 {info["X0_sha256"][:12]}')
    return G8.run_chain(g, X0, a.out, a, info, P)


if __name__ == '__main__':
    main()
