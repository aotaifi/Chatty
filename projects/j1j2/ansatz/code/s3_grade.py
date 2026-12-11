"""s3_grade.py OUT --kind P0|X1|E1|T|M0|MK [--msign marshall|B] --consts B0_CONSTS [--params B0_NPZ] [--thetas t2,..,tk] --X0 X0.npy [--M 1024 --blocks N --burn b --seed s --maxsec T --wchunk 256 --ratios twoswap]
FN grade of the poor-start loop's guides (s3_lib.make_guide: P0 = sgn(B_0)|B_0|, X1 = mode K on B_0 with B_0's consts, T = X1 prod (1 + d_j)), through the SAME walker code as grade_hl.py
(gfmc_aug8.run_chain with grade_hl.GFMCRec: block(), records, E_mix.npy, blocks.npz, result.json unchanged).  Fixed length (no in-run stop rule).
Kinds M0 (P0^M = m|B_0|, m Marshall) and MK (X1^M = M0 u_1^M signed; alpha, E from --consts = the consts of M0, r8x8_poor/m0/consts) are the bad-sign start's grades (docs/designs/2026-12-08_bad_sign_start_8x8.md step 2).
ADDED: walker configurations at every block end (after the resampling) -> OUT/walkers.npy, int8 (burn + blocks, M, 64), flushed every block (for s3_offpool.py of the next round),
and the COST line 'COST stage grade kind ... wall_s ... s_per_block ... <device line>' in progress.txt.
--proj (2026-12-10, symK_8x8): override the params npz's projection (translations | full | full_permbroken = broken test); default = the npz's own, unchanged."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_aug8 as G8, grade_hl as H, s3_lib as L

ST = dict(mm=None, k=0)


class GFMCSave(H.GFMCRec):
    def block(self):
        r = super().block()
        if ST['mm'] is not None and ST['k'] < ST['mm'].shape[0]:
            ST['mm'][ST['k']] = self.X; ST['mm'].flush(); ST['k'] += 1
        return r


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--kind', required=True, choices=['P0', 'X1', 'E1', 'T', 'M0', 'MK']); ap.add_argument('--consts', required=True)
    ap.add_argument('--msign', default='marshall', help='kinds M0 / MK: sign m of the start (marshall; B = sgn Re[w e^{i Im lnB_0}], the known case that makes M0 == P0; wrong = broken)')
    ap.add_argument('--params', default=L.PARAMS_DEFAULT); ap.add_argument('--thetas', default=''); ap.add_argument('--M', type=int, default=1024); ap.add_argument('--dtau', type=float, default=0.1)
    ap.add_argument('--blocks', type=int, default=100); ap.add_argument('--burn', type=int, default=0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--X0', required=True)
    ap.add_argument('--maxsec', type=float, default=1e18); ap.add_argument('--wchunk', type=int, default=256); ap.add_argument('--ratios', default='twoswap', choices=['oneswap', 'twoswap'])
    ap.add_argument('--proj', default=None, choices=['translations', 'full', 'full_permbroken'], help='override the projection of the params npz (default: the one stored in it); full = PK, full_permbroken = BROKEN test only')
    ap.add_argument('--eval_path', default='dedup'); ap.add_argument('--tswc', type=int, default=32); ap.add_argument('--audit', type=int, default=2); ap.add_argument('--audit_tol', type=float, default=1e-11)
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True); prog = os.path.join(a.out, 'progress.txt'); T_WALL = time.time()

    def P(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(prog, 'a').write(line + '\n')
    import jax
    if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('s3_grade: no CUDA device; set G8_ALLOW_CPU=1 for CPU')
    G8.patch_timers(); base = L.Base(a.params, a.consts, proj=a.proj); th = [t for t in a.thetas.split(',') if t]
    g, info = L.make_guide(a.kind, base, thetas=th, wchunk=a.wchunk, ratios=a.ratios, eval_path=a.eval_path, tswc=a.tswc, audit=a.audit, audit_tol=a.audit_tol, rec=True, msign=a.msign)
    info.update(sys=8, arm='s3_' + a.kind + (f'_{len(th)}d' if th else '') + (f'_proj{a.proj}' if a.proj else ''), p=1, M=a.M, dtau=a.dtau, seed=a.seed, wchunk=a.wchunk, burn=a.burn, MED=H.MED, X0=a.X0, X0_sha256=L.sha(a.X0),
                device=str(jax.devices()[0]), jax=jax.__version__, device_line=L.device_line(),
                code_sha256={f: L.sha(os.path.join(HERE, f)) for f in ('s3_grade.py', 's3_lib.py', 'grade_hl.py', 'gfmc_b2.py', 'gfmc_aug8.py', 'pp2_lemma.py', 's1_8x8_lib.py')})
    X0 = np.load(a.X0).astype(np.int8)[:a.M]; assert X0.shape == (a.M, 64), X0.shape
    ST['mm'] = np.lib.format.open_memmap(os.path.join(a.out, 'walkers.npy'), mode='w+', dtype=np.int8, shape=(a.burn + a.blocks, a.M, 64)); ST['k'] = 0
    G8.GFMC = GFMCSave
    P(f'guide s3 {a.kind} proj {base.p.proj} images {base.lat.nI} thetas {len(th)} params {base.params_sha[:12]} consts {base.consts_sha[:12]} alpha {base.alpha:.10f} E {base.E:.9f} M {a.M} seed {a.seed} {info["device_line"]}')
    res = G8.run_chain(g, X0, a.out, a, info, P)
    nb = res['nblocks']; P(f'WALKERS saved {ST["k"]} block-end configurations x {a.M} -> walkers.npy')
    P(f'COST stage grade kind {a.kind} wall_s {time.time() - T_WALL:.0f} blocks {nb} s_per_block {(time.time() - T_WALL) / max(1, nb):.2f} {info["device_line"]}')
    return res


if __name__ == '__main__':
    main()
