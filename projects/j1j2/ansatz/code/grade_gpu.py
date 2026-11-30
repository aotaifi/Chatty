#!/usr/bin/env python3
"""grade_gpu.py MANIFEST.json OUTDIR [--cache DIR] [--threads N] [--no-cache-write] [--known-N X (test only: wrong expected N, must fail loudly)]
GPU version of the exact 6x6 FN grader (grade_tol.py -> round_map.search -> delta0.efn_vec). Same mathematics:
  H_FN[a, S] = D0 + (Vm a)/a  -  K   (rotated orbit basis; K = kept hops J/2 sqrt(n_r/n_r'), Vm = violating hops J/2; bond_split.build),
  a = guide(la) = exp(la - max) normalised to sum n a^2 = 1, floored 1e-15; preconditioner den = 1/max(Dg - th, 1), th = Rayleigh quotient of the start vector;
  alpha grid (0,-0.1,-0.2,-0.3,-0.45,-0.6 [-0.8,-1.0,-1.2]), parabola vertex iterations, best evaluated alpha, N = (E - E0)/36, E' = E at best alpha (round_map.search copied).
What is new: (1) K, Vm, D0 built once per sign table (threaded numpy hop masks), cached on disk under CACHE/<md5 of the sign file>/ and reused by every later process;
(2) K, Vm live on the GPU as BCOO (cuSPARSE spmv, f64); the FN eigensolve is a line-for-line port of scipy.sparse.linalg.lobpcg for one vector (B=None, with M) running on
the GPU, so with mode='faithful' (cold start, tol 1e-6, maxit 60) it follows scipy's iterates; mode='warm' starts each alpha from the eigenvector of the nearest evaluated alpha
and stops at residual `tol` (default 1e-7: the Rayleigh quotient error is ~res^2/gap, so tighter than the CPU's 1e-6 and converged faster); (3) batch mode.
MANIFEST: list of {tag, out, parts:[npy paths of ln A, summed left to right in float64] | table:path, sign: path (default S_R1), mode: faithful|warm (default warm), tol, known:{N, rel}}.
Writes OUT per entry as grade_tol.py does (status, tag, N, alpha, N_alpha0, grid, L, sec, known_rel, ...) plus solver statistics; OUTDIR/batch_timing.json."""
import os, sys, json, time, hashlib, traceback, threading
sys.dont_write_bytecode = True
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS     # constants only (TAB, CSRD, HW, JW, E0, NS); BS.build is replaced by build_host below
from scipy.linalg import eigh as seigh, LinAlgError

SR1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle5_r1/S_R1.npy'
CACHE_DEFAULT = '/project/theorie/a/A.Otaifi/runs/j1j2/speed/grade6/cache'
CJ = 1.307
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()

# ------------------------------------------------------------------ host build (threaded), same arithmetic as bond_split.build
def build_host(n, s, nthreads=16, R=65536):
    D = n.shape[0]; sn = np.sqrt(n); isn = 1.0 / sn
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); assert t1.shape == (D, 72) and t2.shape == (D, 72)
    HW, JW = BS.HW, BS.JW
    def chunk(i0):
        i1 = min(D, i0 + R); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
        d0 = 27.0 - 0.5 * (valid * JW[None, :]).sum(1)
        kept = valid & (s[i0:i1, None] * s[tt] < 0); viol = valid & ~kept
        return (i0, d0, tt[kept].astype(np.int32), kept.sum(1).astype(np.int32), (HW[None, :] * sn[i0:i1, None] * isn[tt])[kept],
                tt[viol].astype(np.int32), viol.sum(1).astype(np.int32), np.broadcast_to(HW[None, :], viol.shape)[viol].astype(np.float32))
    with ThreadPoolExecutor(nthreads) as ex: res = list(ex.map(chunk, range(0, D, R)))
    D0 = np.empty(D); kc = np.empty(D, np.int32); vc = np.empty(D, np.int32)
    for i0, d0, _, kcc, _, _, vcc, _ in res: D0[i0:i0 + len(d0)] = d0; kc[i0:i0 + len(d0)] = kcc; vc[i0:i0 + len(d0)] = vcc
    def cat(k):
        tot = sum(len(r[k]) for r in res); out = np.empty(tot, res[0][k].dtype); o = 0
        for i, r in enumerate(res): m = len(r[k]); out[o:o + m] = r[k]; o += m; res[i] = r[:k] + (None,) + r[k + 1:]   # free the chunk piece
        return out
    return dict(D0=D0, K_cnt=kc, K_ind=cat(2), K_dat=cat(4), V_cnt=vc, V_ind=cat(5), V_dat=cat(7))

def cache_key(sign_path):
    return md5(sign_path)
def cache_dir(root, sign_path): return f'{root}/{cache_key(sign_path)}'
def cache_save(d, H):
    os.makedirs(d, exist_ok=True)
    for k, v in H.items(): np.save(f'{d}/{k}.npy', v)
    json.dump(dict(done=True, K_nnz=int(len(H['K_ind'])), Vm_nnz=int(len(H['V_ind'])), TAB=BS.TAB), open(f'{d}/DONE.json', 'w'))
def cache_load(d):
    if not os.path.exists(f'{d}/DONE.json'): return None
    return {k: np.load(f'{d}/{k}.npy') for k in ('D0', 'K_cnt', 'K_ind', 'K_dat', 'V_cnt', 'V_ind', 'V_dat')}

# ------------------------------------------------------------------ GPU side
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from jax.experimental import sparse as jsp

def to_bcoo(cnt, ind, dat, D, dtype):
    cols = jnp.asarray(ind); rows = jnp.repeat(jnp.arange(D, dtype=jnp.int32), jnp.asarray(cnt), total_repeat_length=len(ind))
    M = jsp.BCOO((jnp.asarray(dat).astype(dtype), jnp.stack([rows, cols], 1)), shape=(D, D), indices_sorted=True, unique_indices=True); del rows, cols
    M.data.block_until_ready(); return M

@jax.jit
def applyA(K, Dg, v): return Dg * v - K @ v
@jax.jit
def matv(K, v): return K @ v
_dot = jax.jit(lambda u, v: jnp.vdot(u, v))
def dot(u, v): return float(_dot(u, v))
_lin3 = jax.jit(lambda x, cx, r, cr, p, cp: x * cx + (r * cr + p * cp))
_lin2 = jax.jit(lambda x, cx, r, cr: x * cx + r * cr)
_prec = jax.jit(lambda den, R, x: (lambda Rr: Rr - x * jnp.vdot(x, Rr))(den * R))

def lobpcg_k1(A, M, x, tol=1e-6, maxit=60, restartControl=20):
    """scipy.sparse.linalg.lobpcg (1.17.1) for X of one column, B=None, Y=None, largest=False, retResidualNormsHistory. Returns (lambda, x, residual history list, n_A_calls).
    Steps and tests follow the scipy source line by line; the small Gram problems go through scipy.linalg.eigh as there."""
    nA = [0]
    def Af(v): nA[0] += 1; return A(v)
    resHist = np.zeros(maxit + 3); myeps = np.sqrt(np.finfo(np.float64).eps)
    x = x * (1.0 / np.sqrt(dot(x, x)))                      # _b_orthonormalize: cholesky + inv of the 1x1 Gram
    AX = Af(x); lam = dot(x, AX)                            # Rayleigh-Ritz of the 1x1 problem (eigh -> lam, vec = 1)
    smallest = np.inf; bestIter = maxit; bestX = x; it = -1; restart = True; forced = False; explicit = False; P = AP = None
    while it < maxit:
        it += 1
        R = AX - x * lam; rn = float(np.sqrt(abs(dot(R, R)))); resHist[it] = rn
        if rn < smallest: smallest = rn; bestIter = it; bestX = x
        elif rn > 2 ** restartControl * smallest: forced = True; AX = Af(x)
        if not (rn > tol): break
        Rr = _prec(M, R, x)                                 # T R, then orthogonalise against x
        v = dot(Rr, Rr)
        if not (v > 0 and np.isfinite(v)): break            # cholesky failed (scipy: warn and break)
        Rr = Rr * (1.0 / np.sqrt(v)); AR = Af(Rr)
        if it > 0:
            vp = dot(P, P)
            if vp > 0 and np.isfinite(vp): ip = 1.0 / np.sqrt(vp); P = P * ip; AP = AP * ip; restart = forced
            else: restart = True
        if rn > myeps and not explicit: explicit = False
        else: explicit = True
        gXAR = dot(x, AR); gRAR = dot(Rr, AR)
        if explicit:
            gRAR = (gRAR + gRAR) / 2; gXAX = dot(x, AX); gXAX = (gXAX + gXAX) / 2; gXBX = dot(x, x); gRBR = dot(Rr, Rr); gXBR = dot(x, Rr)
        else: gXAX = lam; gXBX = 1.0; gRBR = 1.0; gXBR = 0.0
        if not restart:
            gXAP = dot(x, AP); gRAP = dot(Rr, AP); gPAP = dot(P, AP); gXBP = dot(x, P); gRBP = dot(Rr, P)
            if explicit: gPAP = (gPAP + gPAP) / 2; gPBP = dot(P, P)
            else: gPBP = 1.0
            gA = np.array([[gXAX, gXAR, gXAP], [gXAR, gRAR, gRAP], [gXAP, gRAP, gPAP]]); gB = np.array([[gXBX, gXBR, gXBP], [gXBR, gRBR, gRBP], [gXBP, gRBP, gPBP]])
            try: lamv, vec = seigh(gA, gB, check_finite=False)
            except LinAlgError: restart = True
        if restart:
            gA = np.array([[gXAX, gXAR], [gXAR, gRAR]]); gB = np.array([[gXBX, gXBR], [gXBR, gRBR]])
            try: lamv, vec = seigh(gA, gB, check_finite=False)
            except LinAlgError: break
        ii = int(np.argsort(lamv)[0]); lam = float(lamv[ii]); c = vec[:, ii]
        if not restart:
            pp = Rr * c[1] + P * c[2]; app = AR * c[1] + AP * c[2]
        else: pp = Rr * c[1]; app = AR * c[1]
        x = x * c[0] + pp; AX = AX * c[0] + app; P, AP = pp, app
    R = AX - x * lam; rn = float(np.sqrt(abs(dot(R, R)))); resHist[it + 1] = rn
    if rn < smallest: smallest = rn; bestIter = it + 1; bestX = x
    x = bestX; AX = Af(x); gXAX = dot(x, AX); gXBX = dot(x, x)
    lamv, vec = seigh(np.array([[gXAX]]), np.array([[gXBX]]), check_finite=False); lam = float(lamv[0]); cv = float(vec[0, 0])
    x = x * cv; AX = AX * cv; R = AX - x * lam; resHist[bestIter + 1] = float(np.sqrt(abs(dot(R, R))))
    return lam, x, [float(h) for h in resHist[:bestIter + 2]], nA[0]

class Grader:
    def __init__(self, sign_path, cache_root=CACHE_DEFAULT, nthreads=16, write_cache=True):
        self.T = {}; t = time.time()
        n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(sign_path).astype(np.float64); D = len(n); assert n.sum() == 9075135300 and set(np.unique(s)) <= {-1.0, 1.0}
        self.sign_path = sign_path; self.sign_md5 = cache_key(sign_path); self.D = D; d = cache_dir(cache_root, sign_path)
        H = cache_load(d); self.T['md5_sign'] = time.time() - t
        if H is None:
            t = time.time(); H = build_host(n, s, nthreads); self.T['build'] = time.time() - t; self.cached = False; log(f'built K nnz {len(H["K_ind"])} Vm nnz {len(H["V_ind"])} in {self.T["build"]:.1f}s')
            if write_cache: t = time.time(); cache_save(d, H); self.T['cache_write'] = time.time() - t; log(f'cache written {d} {self.T["cache_write"]:.1f}s')
        else: self.cached = True; self.T['cache_read'] = time.time() - t; log(f'cache read {d} {self.T["cache_read"]:.1f}s')
        t = time.time(); self.K = to_bcoo(H['K_cnt'], H['K_ind'], H['K_dat'], D, jnp.float64); self.Vm = to_bcoo(H['V_cnt'], H['V_ind'], H['V_dat'], D, jnp.float64)
        self.D0 = jnp.asarray(H['D0']); self.n = jnp.asarray(n); self.sn = jnp.sqrt(self.n); self.K_nnz = int(len(H['K_ind'])); del H
        self.T['h2d'] = time.time() - t; log(f'on device {self.T["h2d"]:.1f}s; mem {jax.devices()[0].memory_stats().get("bytes_in_use", 0) / 1e9:.1f} GB')
    # ---- same formulas as bond_split.guide / delta0.efn_vec / round_map.moments, lanc
    def guide(self, la):
        la = la - la.max(); a = jnp.exp(la); a = a / jnp.sqrt((self.n * a * a).sum()); return jnp.maximum(a, 1e-15)
    def Hmag(self, b): return self.D0 * b + matv(self.Vm, b) - matv(self.K, self.sn * b) / self.sn
    def moments(self, la):
        a = jnp.exp(la - la.max()); EL = self.Hmag(a) / a; w = self.n * a * a; E = float((w * EL).sum() / w.sum()); assert bool(jnp.isfinite(EL).all()); return E, EL - E
    @staticmethod
    def lanc(la, d, al): return la + jnp.log(jnp.maximum(jnp.abs(1.0 + al * d), np.exp(-60.0))) if al != 0 else la
    def efn_vec(self, la, x0=None, tol=1e-6, maxit=60):
        a = self.guide(la); w = a * self.sn; Dg = self.D0 + matv(self.Vm, a) / a; K = self.K
        x = (w / jnp.linalg.norm(w)) if x0 is None else x0
        th = float(jnp.vdot(x, applyA(K, Dg, x))); den = 1.0 / jnp.maximum(Dg - th, 1.0)
        e, vec, hist, nA = lobpcg_k1(lambda v: applyA(K, Dg, v), den, x, tol=tol, maxit=maxit)
        return dict(E=e, dE_site=(e - BS.E0) / BS.NS, E_guide_var=th, iters=len(hist), res=hist[-1], n_A_calls=nA, warm=x0 is not None), vec
    def search(self, lA, name, mode='warm', tol=None):
        """round_map.search copied (same grid, parabola loop, best alpha); the efn call is the GPU solver. mode faithful: cold start, tol 1e-6 (scipy-equivalent); warm: nearest-alpha start, tol default 1e-7."""
        rec = dict(); lA = jnp.asarray(lA); E, d = self.moments(lA); rec['E_abs_moments'] = E; cache = {}; vecs = {}; rec['solves'] = []
        tl = 1e-6 if mode == 'faithful' else (1e-7 if tol is None else tol)
        def f(al):
            al = round(float(al), 6)
            if al not in cache:
                t = time.time(); x0 = None
                if mode != 'faithful' and vecs: x0 = vecs[min(vecs, key=lambda c: abs(c - al))]
                r, v = self.efn_vec(self.lanc(lA, d, al), x0=x0, tol=tl); r['sec'] = time.time() - t; r['alpha'] = al; cache[al] = r; vecs[al] = v; rec['solves'].append(r)
                log(f'  {name} alpha={al}: dE/site {r["dE_site"]:.9e} iters {r["iters"]} res {r["res"]:.1e} {r["sec"]:.1f}s{" warm" if r["warm"] else ""}')
            return cache[al]['dE_site']
        for al in (0.0, -0.1, -0.2, -0.3, -0.45, -0.6): f(al)
        if min(cache, key=lambda a_: cache[a_]['dE_site']) == -0.6:
            for al in (-0.8, -1.0, -1.2): f(al)
        vtx = None
        for it in range(8):
            cs = sorted(cache); bst = min(cs, key=lambda a_: cache[a_]['dE_site']); near = sorted(sorted(cs, key=lambda c: abs(c - bst))[:3])
            pp = np.polyfit(near, [cache[c]['dE_site'] for c in near], 2)
            if pp[0] <= 0: rec['line_search'] = 'NOT CONVEX'; break
            vtx = float(np.clip(-pp[1] / (2 * pp[0]), min(cs), 0.0))
            if min(abs(vtx - c) for c in cache) < 0.01: break
            f(vtx)
        ak = min(cache, key=lambda a_: cache[a_]['dE_site'])
        rec.update(alpha=ak, alpha_vertex=vtx, N=cache[ak]['dE_site'], N_alpha0=cache[0.0]['dE_site'], E_at_alpha=cache[ak]['E'], E_at_alpha0=cache[0.0]['E'], grid={str(a_): cache[a_]['dE_site'] for a_ in sorted(cache)})
        rec['n_solves'] = len(cache); rec['n_A_calls'] = sum(r['n_A_calls'] for r in rec['solves']); rec['iters_total'] = sum(r['iters'] for r in rec['solves'])
        return ak, d, cache, rec

SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
KNOWN = dict(tag='known_a_s0_c12', parts=[f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy', f'{SC}/c6_tol/s0/cols/c1_si.npy', f'{SC}/c6_tol/s0/cols/c2_si.npy'],
             N=5.942835229354337e-07, alpha=-0.125334, rel=1e-8, source='cpu/result_prof_s0_c12.json (grade_tol.py, job 18328227)')

def known_case(G, nexp=None):
    """Grade the recorded s0 c12 table under S_R1 (faithful mode) and compare to the CPU grade_tol.py record: N rel <= 1e-8 and the same best alpha."""
    lA = load_table(KNOWN)[0]; nexp = KNOWN['N'] if nexp is None else nexp; t = time.time(); ak, _, _, rec = G.search(lA, KNOWN['tag'], mode='faithful')
    rel = abs(rec['N'] / nexp - 1); ok = bool(rel <= KNOWN['rel'] and ak == KNOWN['alpha'])
    return dict(passed=ok, N=rec['N'], N_recorded=nexp, rel=rel, alpha=ak, alpha_recorded=KNOWN['alpha'], tol_rel=KNOWN['rel'], source=KNOWN['source'], mode='faithful', sec=time.time() - t)

def load_table(e):
    parts = e.get('parts') or [e['table']]; lA = np.load(parts[0]).astype(np.float64)
    for p in parts[1:]: lA = lA + np.load(p).astype(np.float64)
    return lA, [md5(p) for p in parts]

def main():
    MAN, OUTD = sys.argv[1:3]; args = sys.argv[3:]
    cache_root = args[args.index('--cache') + 1] if '--cache' in args else CACHE_DEFAULT; nthr = int(args[args.index('--threads') + 1]) if '--threads' in args else 16; wc = '--no-cache-write' not in args
    man = json.load(open(MAN)); os.makedirs(OUTD, exist_ok=True); TT = dict(host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), device=str(jax.devices()[0]), grades=[], manifest=MAN)
    def dumpT(): TT['wall_so_far'] = time.time() - T0; json.dump(TT, open(f'{OUTD}/batch_timing.json', 'w'), indent=1, default=float)
    G = None; cur = None; kc = None; kN = float(args[args.index('--known-N') + 1]) if '--known-N' in args else None
    if any(e.get('sign', SR1) == SR1 for e in man):      # known-case check before any grade, once per process, on the S_R1 K
        G = Grader(SR1, cache_root, nthr, wc); cur = SR1; TT.setdefault('setups', []).append(dict(sign=SR1, sign_md5=G.sign_md5, cached=G.cached, **G.T))
        kc = known_case(G, kN); TT['known_case'] = kc; dumpT(); log(f'KNOWN CASE s0 c12 [faithful] N {kc["N"]:.10e} rel {kc["rel"]:.2e} alpha {kc["alpha"]} -> ' + ('PASS' if kc['passed'] else 'FAIL'))
        if not kc['passed']:
            json.dump(dict(status='KNOWN_CASE_FAILED', known_case=kc), open(f'{OUTD}/KNOWN_CASE_FAILED.json', 'w'), indent=1)
            print(f'VERDICT_GRADE_GPU FAILED known case s0 c12: N {kc["N"]:.10e} vs {kc["N_recorded"]:.10e} rel {kc["rel"]:.2e} (> 1e-8) or alpha {kc["alpha"]} != {kc["alpha_recorded"]}; no table graded', flush=True); sys.stdout.flush(); os._exit(7)
    order = sorted(range(len(man)), key=lambda i: (man[i].get('sign', SR1) != SR1, man[i].get('sign', SR1), i))     # one K at a time: group by sign table
    for i in order:
        e = man[i]; sign = e.get('sign', SR1); mode = e.get('mode', 'faithful')
        res = dict(status='RUNNING', tag=e['tag'], mode=mode, sign=sign, job=os.environ.get('SLURM_JOB_ID'), task=os.environ.get('SLURM_ARRAY_TASK_ID'), host=os.uname().nodename)
        try:
            tg = time.time()
            if cur != sign:
                if G is not None: del G
                import gc; gc.collect(); G = Grader(sign, cache_root, nthr, wc); cur = sign; TT.setdefault('setups', []).append(dict(sign=sign, sign_md5=G.sign_md5, cached=G.cached, **G.T)); dumpT()
            res['sign_md5'] = G.sign_md5; res['known_case'] = kc if kc is not None else dict(passed=None, note='not run: no S_R1 entry in this manifest')
            lA, res['md5_parts'] = load_table(e); assert np.isfinite(lA).all() and lA.shape == (G.D,)
            t = time.time(); ak, _, _, rec = G.search(lA, e['tag'], mode=mode, tol=e.get('tol')); tgrade = time.time() - t
            res.update(N=rec['N'], alpha=ak, N_alpha0=rec['N_alpha0'], grid=rec['grid'], E_at_alpha=rec['E_at_alpha'], alpha_vertex=rec['alpha_vertex'], n_solves=rec['n_solves'], n_A_calls=rec['n_A_calls'],
                       iters_total=rec['iters_total'], solves=rec['solves'], sec_grade=tgrade)
            kn = e.get('known')
            if kn: res['known_N'] = kn['N']; res['known_rel'] = abs(rec['N'] / kn['N'] - 1); res['known_alpha'] = kn.get('alpha'); res['known_pass'] = bool(res['known_rel'] <= kn.get('rel', 1e-8))
            res['sec'] = time.time() - tg; res['status'] = 'DONE'
            log(f'GRADE {e["tag"]} [{mode}] N {rec["N"]:.10e} alpha {ak} grade {tgrade:.1f}s' + (f' known_rel {res["known_rel"]:.2e}' if kn else ''))
        except Exception:
            res['error'] = traceback.format_exc(); res['status'] = 'ERROR'; print(res['error'], flush=True)
        json.dump(res, open(e['out'] + '.tmp', 'w'), indent=1, default=float); os.replace(e['out'] + '.tmp', e['out'])
        TT['grades'].append(dict(tag=e['tag'], mode=mode, status=res['status'], N=res.get('N'), alpha=res.get('alpha'), sec_grade=res.get('sec_grade'), sec=res.get('sec'), iters_total=res.get('iters_total'), n_A_calls=res.get('n_A_calls'), known_rel=res.get('known_rel'))); dumpT()
    TT['status'] = 'DONE'; TT['wall'] = time.time() - T0; dumpT(); log('DONE'); sys.stdout.flush(); os._exit(0)

if __name__ == '__main__': main()
