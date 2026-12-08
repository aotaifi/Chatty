"""gradeL.py (2026-12-07): L-GENERIC COPY of grade_hl.py (sha256 2fa9b575) for the 10x10 FN grades (docs/designs/2026-12-04_10x10_stored_round_design.md
'New code at 10x10', step 1).  What changed against grade_hl.py, and nothing else:
  * guide provider gfmc_bL (= gfmc_b2 on pp2_lemmaL: multi-word dedup keys, so eval_path 'dedup' is exact for N > 64);
  * the network and the constants are CLI inputs: --params NPZ [--params_sha PREFIX] and --consts JSON (alpha, E, w as consts.json); defaults = grade_hl's
    (gfmc_aug8.PROD8 / PROD8_SHA, gfmc_aug8.M1CONSTS, incl. their G8_* env overrides), so an 8x8 call with no new flags builds the same guide;
    mode P0 does not use alpha/E/w (--consts may be omitted at any L: then alpha = 0, E = 0, w = 1, recorded as such);
  * net B0 only (B1 = grade_bare.theta_to_pp2 builds an 8x8 pp2_lemma.PP2);
  * X0 is (M, N) with N = L^2 of the params; MED (centre of the 2 Re lnB decade histogram, a READOUT only) = grade_hl's 8x8 value at N = 64,
    else --med, else 8x8 MED x N/64 (labelled 'MED_scaled' in run_info);
  * run_chain = gfmc_aug8.run_chain (same GFMC calls, records, outputs) with the walker class passed in (no module global), pp2_lemmaL's STATS, and
    --save_X k: the walker configurations X (M, N) int8 after every k-th block (and the last) packed into ONE file Xblocks.npz (block index, X).
Walker arithmetic (GFMCRec.block, P1GuideRec, the guide modes) is grade_hl's; at L = 8 E_mix and E_L per walker are bit-identical to grade_hl
(known case gradeL_known.py, case 1).
CLI: python gradeL.py OUT --mode {P0,F,K,...} --params P.npz [--consts C.json] --M 1024 --blocks N --burn b --seed s --X0 X0.npy [--ratios twoswap --eval_path dedup ...] [--save_X 1]"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gfmc_aug8 as G8                                   # imports gfmc_aug (puts the M1 walker code on sys.path); used for Prof / patch_timers / peak_gib / PROD8 defaults
import gfmc_bL as G2
from gfmc_fn_lib import GFMC, sysres, blocked_error, iat
import pp2_lemmaL as PL

LN10 = math.log(10.0)
MED8 = -67.03209121446969                                # decades8 beta-1 median of 2 lnB at 8x8 (b2_prep.MED_SIZING)
DEC0, DEC1 = -16, 5
ND = DEC1 - DEC0 + 1
EL_EDGES = np.array([-1e9, -3, -2, -1.5, -1.25, -1, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.25, 0.5, 1, 2, 3, 5, 10, 1e9])
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


class GFMCRec(GFMC):
    """grade_hl.GFMCRec with MED an attribute (grade_hl: module constant).  block() arithmetic and RNG calls unchanged."""
    MED = MED8

    def refresh(self, idx):
        super().refresh(idx)
        if not hasattr(self, 'lb'): self.lb = np.zeros(self.M)
        if idx.size: self.lb[idx] = self.g.last_lb

    def _dec(self, lb):
        return np.clip(np.floor((lb - self.MED) / LN10).astype(np.int64), DEC0, DEC1) - DEC0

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
        Vw = self.dFN - g.diag0(self.X); vmix = float(np.sum(w * Vw) / sw)
        elN = self.EL / g.N; hc, _ = np.histogram(elN, EL_EDGES); hw, _ = np.histogram(elN, EL_EDGES, weights=w / sw)
        srt = np.sort(elN)
        rec = dict(V_mixed=vmix, v_max=float(Vw.max()), v_med=float(np.median(Vw)), el_hist_count=hc.tolist(), el_hist_wshare=hw.tolist(), el_max=float(srt[-1]), el_min=float(srt[0]),
                   el_top5=srt[-5:].tolist(), el_med=float(np.median(elN)), el_wmax_at_max=float(w[np.argmax(elN)] / sw))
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
    """P1Guide (gfmc_bL) + last_lb = 2 Re ln B(x) for the rows of the last rows() call; amp() output is only stashed."""
    def amp(self, Z, pre=None):
        l, E = super().amp(Z, pre); self._lx = l; return l, E

    def rows(self, X):
        out = super().rows(X); self.last_lb = 2.0 * np.real(self._lx[:X.shape[0]]); return out


def load_consts(path):
    c = json.load(open(path)); return float(c['alpha']), float(c['E']), complex(*c['w'])


def build_guide(mode='K', params=None, params_sha=None, consts=None, wchunk=256, dtype='f64', noise=0.0, broken=None, theta=None, s1=None, c0=None, ratios='oneswap',
                eval_path=None, tswc=32, audit=2, audit_tol=None, precision='f64', guard_sel='target', delta=0.1):
    """returns (P1GuideRec, info).  params/consts None -> grade_hl's defaults (gfmc_aug8.PROD8 + PROD8_SHA, gfmc_aug8.M1CONSTS)."""
    assert mode != 'S1' or (theta is not None or s1 is not None), 'mode S1 needs --theta'
    assert mode != 'C0' or c0 is not None or theta is not None, 'mode C0 needs --theta or c0'
    if mode == 'C0' and c0 is None:
        import exp1_c0_net as C0M; c0 = C0M.C0Net.load(theta)
    if params is None:                                  # grade_hl's defaults (8x8 rb8_prod with M1's constants, every mode)
        params, params_sha = G8.PROD8, G8.PROD8_SHA
        if consts is None: consts = G8.M1CONSTS
    psha = sha(params)
    if params_sha: assert psha.startswith(params_sha), f'params sha256 {psha[:16]} != {params_sha}'
    p0 = PL.PP2.from_rbmpp_npz(params)
    if consts is None and mode != 'P0': raise ValueError('gradeL: --consts (alpha, E, w of this network) is required for mode ' + mode)
    if consts is not None: al, E, w = load_consts(consts)
    else: al, E, w = 0.0, 0.0, 1.0 + 0j                  # P0 without constants: alpha/E/w unused by the P0 ratio (s(x) s(y)|r|, s = sgn Re[w e^{i Im lnB}]: w = 1 -> sign of Re B)
    inf = dict(net='B0', mode=mode, noise=noise, delta=(delta if mode == 'F' else None), ratios=ratios, eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, precision=precision, guard_sel=guard_sel,
               params=os.path.abspath(params), params_sha256=psha, L=p0.L, N=p0.lat.N, proj=p0.proj, alpha=al, E=E, w=[w.real, w.imag], consts=(os.path.abspath(consts) if consts else None),
               consts_sha256=(sha(consts) if consts else None))
    if mode in G2.EB_MODES: inf.update(ej_c=G2.EB_MODES[mode], ej_f0=G2.EJ_F0, ej_EP=G2.EJ_EP)
    if mode in G2.EJ_MODES: inf.update(ej_c=G2.EJ_MODES[mode], ej_f0=G2.EJ_F0, ej_EP=G2.EJ_EP)
    if mode == 'C0': inf.update(theta=theta, theta_sha256=(sha(theta) if theta else None), c0_arch=getattr(c0, 'ARCH', 'object'))
    if mode == 'S1' and theta is not None: inf.update(theta=theta, theta_sha256=sha(theta))
    g = P1GuideRec(p0, al, E, w, chunk=wchunk, dtype=dtype, mode=mode, noise=noise, broken=broken, s1_theta=theta, s1=s1, c0=c0, s1_consts=consts if mode == 'S1' else None, ratios=ratios,
                   eval_path=eval_path, tswc=tswc, audit=audit, audit_tol=audit_tol, precision=precision, guard_sel=guard_sel, delta=delta)
    return g, inf


def run_chain(g, X0, out, a, info, P, cls=GFMCRec):
    """gfmc_aug8.run_chain (same loop, records, outputs) with the walker class `cls`, pp2_lemmaL STATS and the --save_X pack."""
    PROF = G8.PROF; N = g.N; M = X0.shape[0]; os.makedirs(out, exist_ok=True); jl = open(os.path.join(out, 'blocks.jsonl'), 'a')
    G8.patch_timers()
    if not hasattr(PL.two_swap_ratios, '__wrapped__'): PROF.wrap(PL, 'two_swap_ratios', 'lemma')
    if not hasattr(PL.one_swap_ratios, '__wrapped__'): PROF.wrap(PL, 'one_swap_ratios', 'plain')
    json.dump(info, open(os.path.join(out, 'run_info.json'), 'w'), indent=1, default=float)
    if not hasattr(g.rows, '__wrapped__'): PROF.wrap(g, 'rows', 'rows')
    t0 = time.perf_counter(); s0 = PROF.snap(); gf = cls(g, X0, a.dtau, a.seed); t_init = time.perf_counter() - t0; s1 = PROF.snap()
    init = dict(sec=t_init, rows=getattr(g, 'n_rows', None), t={k: s1[0].get(k, 0) - s0[0].get(k, 0) for k in s1[0]}, compiles=s1[2] - s0[2], sec_compile=s1[3] - s0[3], peak_GiB=G8.peak_gib())
    P(f'init rows {M} walkers {t_init:.1f}s compiles {init["compiles"]} ({init["sec_compile"]:.1f}s) peak {init["peak_GiB"]:.2f} GiB')
    np.save(os.path.join(out, 'X0.npy'), X0)
    tot = a.burn + a.blocks; rec = []; tstart = time.perf_counter(); status = 'OK'; stopped = False; Xs = []; Xb = []; sx = int(getattr(a, 'save_X', 0) or 0)
    for b in range(tot):
        sn0 = PROF.snap(); st0 = dict(PL.STATS); n_rows0 = getattr(g, 'n_rows', 0); calls0 = getattr(g, 'n_calls', 0)
        tb = time.perf_counter()
        try:
            r = gf.block()
        except FloatingPointError as e:
            status = f'NAN {e}'; P(f'ABORT block {b + 1}: {e}'); break
        sec = time.perf_counter() - tb; sn1 = PROF.snap(); st1 = dict(PL.STATS)
        dt = {k: sn1[0].get(k, 0) - sn0[0].get(k, 0) for k in sn1[0]}
        r.update(block=b, sec=sec, rows=getattr(g, 'n_rows', 0) - n_rows0, calls=getattr(g, 'n_calls', 0) - calls0, t=dt, compiles=sn1[2] - sn0[2],
                 sec_compile=sn1[3] - sn0[3], peak_GiB=G8.peak_gib(), M=M, stats={k: st1.get(k, 0) - st0.get(k, 0) for k in st1 if isinstance(st1[k], (int, float))},
                 phase_checked=0, phase_fallback=0)
        r['xhash'] = int(hashlib.sha256(np.ascontiguousarray(gf.X).tobytes()).hexdigest()[:15], 16)
        r['logw_ok'] = bool(np.isfinite(r['emix']) and np.isfinite(r['egrow'])); rec.append(r)
        if sx and ((b + 1) % sx == 0 or b + 1 == tot): Xs.append(np.array(gf.X, np.int8)); Xb.append(b)
        jl.write(json.dumps(r, default=float) + '\n'); jl.flush()
        P(f'block {b + 1}/{tot} E_mix/N {r["emix"] / N:.8f} E_grow/N {r["egrow"] / N:.8f} ess {r["ess"]:.1f} elvar {r["elvar"]:.4f} hops {r["hops"]} iters {r["iters"]} '
          f'rows {r["rows"]} calls {r["calls"]} sec {sec:.2f} rows_sec {dt.get("rows", sec):.2f} compiles {r["compiles"]} ({r["sec_compile"]:.1f}s) peak {r["peak_GiB"]:.2f}GiB')
        if not r['logw_ok']: status = 'NAN energy'; P(f'ABORT block {b + 1}: non-finite energy'); break
        if time.perf_counter() - tstart > a.maxsec: stopped = True; P(f'MAXSEC reached at block {b + 1}'); break
    nb = len(rec); em = np.array([r['emix'] for r in rec[a.burn:]])
    np.save(os.path.join(out, 'E_mix.npy'), em / N); np.save(os.path.join(out, 'E_mix_all.npy'), np.array([r['emix'] for r in rec]) / N)
    if Xs: np.savez_compressed(os.path.join(out, 'Xblocks.npz'), block=np.array(Xb), X=np.stack(Xs))
    keys = ('emix', 'egrow', 'ess', 'elvar', 'hops', 'iters', 'xhash', 'sec', 'rows', 'calls', 'compiles', 'sec_compile', 'peak_GiB')
    np.savez(os.path.join(out, 'blocks.npz'), burn=a.burn, dtau=a.dtau, M=M, N=N, **{k: np.array([r[k] for r in rec]) for k in keys})
    res = dict(args=vars(a), info=info, nblocks=nb, completed=bool(not stopped and status == 'OK' and nb == tot), status=status, N=N, init=init,
               prof_cum={k: v for k, v in PROF.t.items()}, prof_n=dict(PROF.n), events={k: v for k, v in PROF.ev.items()}, guide_stats=g.stats())
    if len(em) >= 32:
        m, errs, tau = blocked_error(em); res['mix'] = dict(E_site=m / N, err_site=max(errs[-4:]) / N, err_level0_site=errs[0] / N, tau_blocking=tau, tau_int_blocks=iat(em))
    json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1, default=float)
    P(f'GRADEL_DONE status {status} blocks {nb}/{tot} completed {res["completed"]}')
    return res


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--M', type=int, default=1024); ap.add_argument('--dtau', type=float, default=0.1)
    ap.add_argument('--blocks', type=int, default=100); ap.add_argument('--burn', type=int, default=0); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--X0', required=True)
    ap.add_argument('--maxsec', type=float, default=1e18); ap.add_argument('--wchunk', type=int, default=128)
    ap.add_argument('--params', default=None, help='rbmpp params npz (default gfmc_aug8.PROD8, i.e. rb8_prod or $G8_PROD8)'); ap.add_argument('--params_sha', default=None, help='sha256 prefix the params file must have (default: G8 PROD8_SHA when --params is omitted)')
    ap.add_argument('--consts', default=None, help='consts.json (alpha, E, w) of the network (default gfmc_aug8.M1CONSTS; mode P0 needs none)')
    ap.add_argument('--med', type=float, default=None, help='centre of the 2 Re lnB decade readout (default: 8x8 MED at N = 64, else 8x8 MED x N/64)')
    ap.add_argument('--save_X', type=int, default=0, help='save walker X after every k-th block (and the last) into Xblocks.npz (0 = off)')
    ap.add_argument('--mode', default='K', choices=['K', 'P0', 'C0', 'E1', 'E1n', 'S1', 'F', 'SN'] + list(G2.EJ_MODES) + list(G2.EB_MODES)); ap.add_argument('--noise', type=float, default=0.0); ap.add_argument('--delta', type=float, default=0.1)
    ap.add_argument('--ratios', default='oneswap', choices=['oneswap', 'twoswap'])
    ap.add_argument('--eval_path', default=None, choices=[None, 'old', 'pack', 'dedup']); ap.add_argument('--tswc', type=int, default=32)
    ap.add_argument('--audit', type=int, default=2); ap.add_argument('--audit_tol', type=float, default=None)
    ap.add_argument('--precision', default='f64', choices=['f64', 'f32']); ap.add_argument('--guard_sel', default='target', choices=['target', 'maxr1', 'random'])
    ap.add_argument('--theta', default=None)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv); os.makedirs(a.out, exist_ok=True); prog = os.path.join(a.out, 'progress.txt')

    def P(msg):
        line = f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {msg}'; print(line, flush=True); open(prog, 'a').write(line + '\n')
    import jax
    if 'cuda' not in str(jax.devices()[0]).lower() and not os.environ.get('G8_ALLOW_CPU'): sys.exit('gradeL: no CUDA device (%s); set G8_ALLOW_CPU=1 for CPU' % jax.devices()[0])
    g, info = build_guide(a.mode, a.params, a.params_sha, a.consts, a.wchunk, noise=a.noise, theta=a.theta, ratios=a.ratios, eval_path=a.eval_path, tswc=a.tswc, audit=a.audit,
                          audit_tol=a.audit_tol, precision=a.precision, guard_sel=a.guard_sel, delta=a.delta)
    N = info['N']; med = a.med if a.med is not None else (MED8 if N == 64 else MED8 * N / 64.0)
    cls = type('GFMCRecL', (GFMCRec,), dict(MED=med))
    info.update(sys=info['L'], arm='p1_guide_B0' + ('' if a.mode == 'K' else '_' + a.mode), p=1, M=a.M, dtau=a.dtau, seed=a.seed, wchunk=a.wchunk, burn=a.burn, MED=med,
                MED_scaled=bool(a.med is None and N != 64), X0=os.path.abspath(a.X0), X0_sha256=sha(a.X0), device=str(jax.devices()[0]), jax=jax.__version__,
                code_sha256={f: sha(os.path.join(HERE, f)) for f in ('gradeL.py', 'gfmc_bL.py', 'pp2_lemmaL.py', 'gfmc_aug8.py', 'gfmc_aug.py')},
                gfmc_fn_lib_sha256=sha(sys.modules['gfmc_fn_lib'].__file__))
    X0 = np.load(a.X0).astype(np.int8)[:a.M]; assert X0.shape == (a.M, N), (X0.shape, N)
    assert np.all(X0.sum(1) == 0), 'X0 rows must have zero magnetisation'
    P(f'gradeL L {info["L"]} mode {a.mode} delta {info["delta"]} alpha {info["alpha"]:.10f} E {info["E"]:.9f} w {info["w"][0]:.3f},{info["w"][1]:.3f} M {a.M} dtau {a.dtau} seed {a.seed} '
      f'ratios {a.ratios} eval_path {a.eval_path} device {info["device"]} params {info["params_sha256"][:12]} X0 {info["X0_sha256"][:12]}')
    return run_chain(g, X0, a.out, a, info, P, cls)


if __name__ == '__main__':
    main()
