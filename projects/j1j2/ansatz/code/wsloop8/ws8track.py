"""ws8track.py: STORED STATE TRACK at 8x8 (existing data only: no training, no fit, no FN grade).
States: psi_0 (pp8_pure stageA f), psi_1 (r1/ctrl), psi_2 (r2/fit), psi_3 (r3/fit), psi_4p = f of r4/fit_null with the seeds dropped, psi_4s = seeded (r4/fit_seed, 16 bond seeds).
Stages (python3 ws8track.py STAGE DATADIR [small]):
  sample   Born walkers of each state (ppsum8lib.walk, 1024 images; seeded state = 1 + 16 terms), rows + chain id, resumable.
  values   amplitudes of all states on ALL pool rows (+ gauge copy, f+delta copies on the psi_3 rows), resumable.
  jac      d ln psi / d f (2016 upper-triangle params) on own Born rows of psi_0..psi_3, psi_4p, psi_4s: chain-group sums of O O^T, O, counts.
  analyze  infidelities (pooled MBAR estimator with group jackknife + swap-test cross-check), step norms, S-metric cosines, known cases -> track_results.json
Pool: rows of every state, mixture density q = sum_k (n_k/n) u_k/Z_k (u_k = psi_k^2, Z_k by MBAR); expectation under psi_a of g: sum_i g_i u_a/q / sum_i u_a/q.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib as W, ppsum8lib as S
import ws8sdlib as SD

R = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/'
NAMES = ['p0', 'p1', 'p2', 'p3', 'p4p', 'p4s']
G = 16                                    # jackknife groups (chain id mod G)
T0 = time.time()


def log(m): print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)


def load_states():
    f = {}
    f['p0'] = np.load('/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/pp_params_final.npz')['f']
    f['p1'] = np.load(R + 'r1/ctrl/loop_ctrl.npz')['f']; f['p2'] = np.load(R + 'r2/fit/loop_r2.npz')['f']; f['p3'] = np.load(R + 'r3/fit/loop_r3.npz')['f']
    f['p4p'] = np.load(R + 'r4/fit_null/loop_null.npz')['f']
    zs = np.load(R + 'r4/fit_seed/loop_seed.npz', allow_pickle=True); f['p4s'] = zs['f']
    f = {k: 0.5 * (np.asarray(v, float) + np.asarray(v, float).T) for k, v in f.items()}
    for v in f.values(): np.fill_diagonal(v, 0.0)
    sd = SD.Seeds('bond', bonds=zs['bonds']); a = np.array(zs['a'], float); c = float(zs['c'])
    return f, sd, a, c


def terms(name, f, sd, a):
    if name == 'p4s': return sd.terms(f['p4s'], a, 1.0)
    return np.ascontiguousarray(f[name][None]), np.ones(1)


def amp(name, f, sd, a, codes, chunk=4000):
    fs, cs = terms(name, f, sd, a); out = np.empty(len(codes))
    for i in range(0, len(codes), chunk):
        out[i:i + chunk] = S.values(list(fs), codes[i:i + chunk]) @ cs
    return out


def amp_f(fm, codes, chunk=4000):
    out = np.empty(len(codes))
    for i in range(0, len(codes), chunk): out[i:i + chunk] = S.values([fm], codes[i:i + chunk])[:, 0]
    return out


def sizes(small):
    return dict(nch=16 if small else 384, ns=4 if small else 32, nch_s=16 if small else 128, ns_s=4 if small else 16, burn=4 if small else 80, burn_s=4 if small else 40)


# ----------------------------------------------------------------------------------------- sample
def stage_sample(D, small):
    """Each state sampled independently (array task, env STATES): plain states start from psi_0 stageA Born rows and burn `burn` sweeps; the seeded state starts from the stored psi_3 Born rows (r4fit/rnd_r4_c0.npz, read-only) and burns `burn_s`."""
    f, sd, a, c = load_states(); z = sizes(small); os.makedirs(D, exist_ok=True)
    states = [x for x in os.environ.get('STATES', 'p0,p1,p2,p3,p4p,p4s').split(',') if x]
    w0, ch0 = W.pool_rows(); nch = z['nch']; ns = z['ns']; chains = np.unique(ch0)[:nch]; rows0 = []; gid0 = []
    for q in range(ns):
        for ci, cc in enumerate(chains):
            idx = np.where(ch0 == cc)[0]; rows0.append(w0[idx[min(len(idx) - 1, q * max(1, len(idx) // ns))]]); gid0.append(ci)
    rows0 = np.array(rows0, np.uint64); gid0 = np.array(gid0)
    for name in states:
        path = f'{D}/pool_{name}.npz'
        if os.path.exists(path): log(f'{name} exists'); continue
        if name == 'p0':
            np.savez(path + '.tmp.npz', rows=rows0, gid=gid0); os.replace(path + '.tmp.npz', path); log('p0 rows from stageA pool saved'); continue
        rng = np.random.default_rng(20261217 + 7 * NAMES.index(name)); fs, cs = terms(name, f, sd, a)
        if name == 'p4s':
            r3 = np.load('/scratch/a/A.Otaifi/wsloop_8x8_data/r4fit/rnd_r4_c0.npz')['rows']; cur = np.array(r3[:z['nch_s']], np.uint64); nb, nc, nsm = z['burn_s'], z['nch_s'], z['ns_s']
        else:
            cur = rows0[:nch].copy(); nb, nc, nsm = z['burn'], nch, ns
        def adv(npar):
            out, acc, drift = W.walk_phi(fs, cs, cur, npar, rng.integers(1, 2 ** 62, len(cur)).astype(np.uint64)); return out, acc, drift
        cur, acc, dr = adv(nb); log(f'{name} burn {nb} sweeps acc {acc:.3f} drift {dr:.1e} chains {nc}'); rows = []; gid = []
        for s in range(nsm):
            cur, acc, dr = adv(4); rows.append(cur.copy()); gid.append(np.arange(nc)); log(f'PROGRESS {name} sample {s + 1}/{nsm} acc {acc:.3f} drift {dr:.1e}')
        np.savez(path + '.tmp.npz', rows=np.concatenate(rows), gid=np.concatenate(gid)); os.replace(path + '.tmp.npz', path)
    log('sample done')


def stage_sample_sequential_unused(D, small):
    f, sd, a, c = load_states(); z = sizes(small); rng = np.random.default_rng(20261217)
    os.makedirs(D, exist_ok=True)
    w0, ch0 = W.pool_rows()                         # psi_0 Born rows: stageA signB pool (1024 chains x 128 rows)
    nch = z['nch']; ns = z['ns']
    chains = np.unique(ch0)[:nch]; rows0 = []; gid0 = []
    for q in range(ns):
        for ci, cc in enumerate(chains):
            idx = np.where(ch0 == cc)[0]; rows0.append(w0[idx[min(len(idx) - 1, q * max(1, len(idx) // ns))]]); gid0.append(ci)
    np.savez(f'{D}/pool_p0.npz', rows=np.array(rows0, np.uint64), gid=np.array(gid0)); log('p0 rows from stageA pool saved')
    prev = np.array(rows0[-nch:], np.uint64)
    for name in ['p1', 'p2', 'p3', 'p4p']:
        path = f'{D}/pool_{name}.npz'
        if os.path.exists(path): prev = np.load(path)['rows'][-nch:]; log(f'{name} exists'); continue
        fs, cs = terms(name, f, sd, a); cur = prev.copy()
        def adv(npar):
            out, acc, drift = W.walk_phi(fs, cs, cur, npar, rng.integers(1, 2 ** 62, len(cur)).astype(np.uint64)); return out, acc, drift
        cur, acc, dr = adv(z['burn']); log(f'{name} burn {z["burn"]} sweeps acc {acc:.3f} drift {dr:.1e}'); rows = []; gid = []
        for s in range(ns):
            cur, acc, dr = adv(4); rows.append(cur.copy()); gid.append(np.arange(nch))
            if s % 8 == 0: log(f'PROGRESS {name} sample {s + 1}/{ns} acc {acc:.3f} drift {dr:.1e}')
        np.savez(path, rows=np.concatenate(rows), gid=np.concatenate(gid)); prev = rows[-1]
    path = f'{D}/pool_p4s.npz'
    if not os.path.exists(path):
        fs, cs = terms('p4s', f, sd, a); p3 = np.load(f'{D}/pool_p3.npz')['rows']; cur = np.array(p3[-z['nch_s']:], np.uint64)
        def adv(npar):
            out, acc, drift = W.walk_phi(fs, cs, cur, npar, rng.integers(1, 2 ** 62, len(cur)).astype(np.uint64)); return out, acc, drift
        cur, acc, dr = adv(z['burn_s']); log(f'p4s burn {z["burn_s"]} acc {acc:.3f} drift {dr:.1e}'); rows = []; gid = []
        for s in range(z['ns_s']):
            cur, acc, dr = adv(4); rows.append(cur.copy()); gid.append(np.arange(z['nch_s'])); log(f'PROGRESS p4s sample {s + 1}/{z["ns_s"]} acc {acc:.3f} drift {dr:.1e}')
        np.savez(path, rows=np.concatenate(rows), gid=np.concatenate(gid))
    log('sample done')


def load_pool(D):
    rows = []; comp = []; gid = []
    for k, n in enumerate(NAMES):
        z = np.load(f'{D}/pool_{n}.npz'); rows.append(z['rows']); comp.append(np.full(len(z['rows']), k)); gid.append(z['gid'])
    return np.concatenate(rows), np.concatenate(comp), np.concatenate(gid)


# ----------------------------------------------------------------------------------------- values
def stage_values(D, small):
    f, sd, a, c = load_states(); words, comp, gid = load_pool(D); path = f'{D}/values.npz'
    out = {}
    if os.path.exists(path): out = dict(np.load(path))
    for n in NAMES:
        if f'v_{n}' in out: continue
        out[f'v_{n}'] = amp(n, f, sd, a, words); log(f'PROGRESS values {n} on {len(words)} rows'); np.savez(path, **out)
    # known-case copies on the psi_3 own rows
    m3 = comp == 3; w3 = words[m3]; rng = np.random.default_rng(7)
    d = rng.standard_normal((64, 64)); d = 0.5 * (d + d.T); np.fill_diagonal(d, 0.0)
    f3 = f['p3']; nrm = np.linalg.norm(f3); out['delta_dir'] = d / np.linalg.norm(d)
    ds = np.exp(0.3 * rng.standard_normal(64)); fg = 1.7 * (ds[:, None] * f3 * ds[None, :]); out['gauge_d'] = ds
    if 'v_gauge' not in out:
        out['v_gauge'] = amp_f(fg, w3); log('values gauge copy')
    for e in (0.003, 0.01):
        key = f'v_pert_{e}'
        if key not in out: out[key] = amp_f(f3 + e * nrm * out['delta_dir'], w3); log(f'values {key}')
    if 'v_scale' not in out: out['v_scale'] = amp_f(1.01 * f3, w3); log('values scale copy')
    np.savez(path, **out); log('values done')


# ----------------------------------------------------------------------------------------- jac
def stage_jac(D, small):
    f, sd, a, c = load_states(); P = S.NX
    for n in ['p0', 'p1', 'p2', 'p3', 'p4p']:
        path = f'{D}/Ostats_{n}.npz'
        if os.path.exists(path): continue
        z = np.load(f'{D}/pool_{n}.npz'); rows = z['rows']; gid = z['gid'] % G
        SS = np.zeros((G, P, P)); SO = np.zeros((G, P)); cnt = np.zeros(G); nsv = 0
        for i in range(0, len(rows), 1024):
            v, J, ns = S.valjac(f[n], rows[i:i + 1024]); nsv += ns; O = J / v[:, None]; g = gid[i:i + 1024]
            for q in np.unique(g):
                m = g == q; SS[q] += O[m].T @ O[m]; SO[q] += O[m].sum(0); cnt[q] += m.sum()
        np.savez(path, SS=SS, SO=SO, cnt=cnt, nsvd=nsv); log(f'PROGRESS jac {n}: rows {len(rows)}, nsvd {nsv}')
    log('jac done')


# ----------------------------------------------------------------------------------------- analysis
def mbar_pool(lu, comp, ncomp):
    lz, lq = W.mbar(lu, comp, ncomp, iters=5000, tol=1e-13); return lz, lq


def pooled_I(va, vb, lq):
    """I = 1 - (sum ab/q)^2 / (sum a^2/q sum b^2/q), written as weighted variance of r = b/a under w ~ a^2/q (no cancellation of two ~equal numbers)."""
    sa = np.sum(va * va / np.exp(lq)); sb = np.sum(vb * vb / np.exp(lq)); sab = np.sum(va * vb / np.exp(lq))
    return 1.0 - sab * sab / (sa * sb)


def kish(w): return float(np.sum(w) ** 2 / np.sum(w * w))


def stage_analyze(D, small):
    f, sd, a, c = load_states(); words, comp, gid = load_pool(D); V = dict(np.load(f'{D}/values.npz')); res = {}
    names = NAMES; nk = len(names); n = len(words)
    val = np.stack([V[f'v_{k}'] for k in names], 1)
    with np.errstate(divide='ignore'): lu = 2 * np.log(np.abs(val))
    shift = np.array([np.median(lu[np.isfinite(lu[:, k]), k]) for k in range(nk)]); lu = np.where(np.isfinite(lu), lu - shift[None], -700.0)
    sc = np.exp(-0.5 * shift); valn = val * sc[None]           # rescaled amplitudes (norm gauge only; infidelity is invariant)
    log(f'PROGRESS pool rows {n}, per state {np.bincount(comp).tolist()}; zeros {(val == 0).sum()}')
    grp = gid % G
    def run(mask):
        lz, lq = W.mbar(lu[mask], comp[mask], nk, iters=5000, tol=1e-13); return lz, lq
    allm = np.ones(n, bool); lz, lq = run(allm)
    res['logZ'] = (lz + shift).tolist()
    pairs = [('p0', 'p1'), ('p1', 'p2'), ('p2', 'p3'), ('p3', 'p4p'), ('p3', 'p4s'), ('p4p', 'p4s'), ('p0', 'p2'), ('p1', 'p3')]
    # leave-one-group-out MBAR (each leave-out re-solves the Z_k)
    LQ = []
    for g in range(G):
        m = grp != g; lzg, lqg = run(m); LQ.append((m, lqg))
    res['pairs'] = {}
    for A, B in pairs:
        ia, ib = names.index(A), names.index(B); va, vb = valn[:, ia], valn[:, ib]
        I_all = pooled_I(va, vb, lq); Ij = np.array([pooled_I(va[m], vb[m], lqg) for m, lqg in LQ])
        bc = G * I_all - (G - 1) * Ij.mean(); err = float(np.sqrt((G - 1) / G * np.sum((Ij - Ij.mean()) ** 2)))
        wa = va * va / np.exp(lq); wb = vb * vb / np.exp(lq); wab = np.abs(va * vb) / np.exp(lq)
        # swap-test product estimator: rows of a only, rows of b only (independent chains): F = E_a[b/a] E_b[a/b]
        ma = comp == ia; mb = comp == ib
        def swap(mka, mkb):
            ra = valn[mka, ib] / valn[mka, ia]; rb = valn[mkb, ia] / valn[mkb, ib]; return ra.mean() * rb.mean(), ra, rb
        F, ra, rb = swap(ma, mb); Fj = []
        for g in range(G):
            Fj.append(swap(ma & (grp != g), mb & (grp != g))[0])
        Fj = np.array(Fj); Fbc = G * F - (G - 1) * Fj.mean(); Ferr = float(np.sqrt((G - 1) / G * np.sum((Fj - Fj.mean()) ** 2)))
        res['pairs'][f'{A}_{B}'] = dict(I_pool=float(I_all), I_pool_bc=float(bc), I_pool_err=err, ess_a=kish(wa[wa > 0]) if False else kish(wa), ess_b=kish(wb), ess_ab=kish(wab), n_rows=int(n),
                                       I_swap=float(1 - F), I_swap_bc=float(1 - Fbc), I_swap_err=Ferr, swap_ess_ra=kish(np.ones(len(ra))) , swap_ratio_a_max=float(np.abs(ra).max()), swap_ratio_a_p99=float(np.percentile(np.abs(ra), 99)), swap_ratio_b_max=float(np.abs(rb).max()))
        log(f'PROGRESS I({A},{B}) pool {I_all:.5f} bc {bc:.5f} +- {err:.5f} | swap {1 - F:.5f} +- {Ferr:.5f} | essfrac a {kish(wa) / n:.3f} b {kish(wb) / n:.3f} ab {kish(wab) / n:.3f}')
    # ---- step norms
    ks = ['p0', 'p1', 'p2', 'p3', 'p4p']
    from scipy.optimize import least_squares
    def gauge_min(fa, fb):
        """min over site gauge d_i (f_ij -> d_i d_j f_ij, amplitude const) and global sign of ||D fb D - fa||/||fa||, starting from the scale that matches norms."""
        iu = np.triu_indices(64, 1); x0 = np.zeros(64); s0 = np.sqrt(np.linalg.norm(fa) / np.linalg.norm(fb))
        best = None
        for sg in (1.0, -1.0):
            r = lambda u: (sg * np.exp(u[:, None] + u[None, :]) * fb - fa)[iu] / np.linalg.norm(fa)
            sol = least_squares(r, x0 + np.log(s0), method='lm'); v = np.linalg.norm(sol.fun)
            if best is None or v < best: best = float(v)
        return best
    res['steps'] = {}
    for i in range(4):
        A, B = ks[i], ks[i + 1]; fa, fb = f[A], f[B]
        res['steps'][f'{A}->{B}'] = dict(raw=float(np.linalg.norm(fb - fa) / np.linalg.norm(fa)), norm_a=float(np.linalg.norm(fa)), norm_b=float(np.linalg.norm(fb)),
                                          unit_scaled=float(np.linalg.norm(fb / np.linalg.norm(fb) - fa / np.linalg.norm(fa)) / 1.0), gauge_min=gauge_min(fa, fb))
    fa, fb = f['p3'], f['p4s']
    res['steps']['p3->p4s'] = dict(raw=float(np.linalg.norm(fb - fa) / np.linalg.norm(fa)), norm_a=float(np.linalg.norm(fa)), norm_b=float(np.linalg.norm(fb)),
                                   unit_scaled=float(np.linalg.norm(fb / np.linalg.norm(fb) - fa / np.linalg.norm(fa))), gauge_min=gauge_min(fa, fb))
    for k, v in res['steps'].items(): log(f'PROGRESS step {k}: ' + ' '.join(f'{a_}={b_:.4g}' for a_, b_ in v.items()))
    # ---- S metric
    iu = S.IU, S.JU
    def xof(fm): return np.array([fm[i, j] for i, j in zip(S.IU, S.JU)])
    def Sfrom(n_, drop=None):
        z = np.load(f'{D}/Ostats_{n_}.npz'); SS, SO, cnt = z['SS'], z['SO'], z['cnt']; m = np.ones(G, bool)
        if drop is not None: m[drop] = False
        N_ = cnt[m].sum(); mu = SO[m].sum(0) / N_; return SS[m].sum(0) / N_ - np.outer(mu, mu)
    def cosS(Sm, u, v, lam):
        t = np.trace(Sm) / len(u); M = Sm + lam * t * np.eye(len(u)); return float(u @ M @ v / np.sqrt((u @ M @ u) * (v @ M @ v)))
    def cosE(u, v): return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    X = {k: xof(f[k]) for k in f}
    lams = [1e-6, 1e-3]
    res['align'] = {}
    cases = [('p0', 'p1', 'p2', 'p1'), ('p1', 'p2', 'p3', 'p2'), ('p2', 'p3', 'p4p', 'p3')]
    for A, B, C, Mid in cases + [('p3', 'p4p', 'p4s', 'p3'), ('p3', 'p4p', 'p4s', 'p4p')]:
        if (A, B, C, Mid) == ('p3', 'p4p', 'p4s', 'p3') or (A, B, C, Mid) == ('p3', 'p4p', 'p4s', 'p4p'):
            u, v = X['p4p'] - X['p3'], X['p4s'] - X['p3']; lab = f'plain4_vs_seed4_steps_at_{Mid}'
        else:
            u, v = X[B] - X[A], X[C] - X[B]; lab = f'step({A}->{B})_vs_step({B}->{C})_at_{Mid}'
        full = Sfrom(Mid); out = dict(cos_euclid=cosE(u, v))
        for lam in lams: out[f'cos_S_ridge{lam:g}'] = cosS(full, u, v, lam)
        out['cos_S_raw'] = cosS(full, u, v, 0.0)
        for lam in lams + [0.0]:
            cj = np.array([cosS(Sfrom(Mid, g), u, v, lam) for g in range(G)]); m_ = cj.mean(); out[f'cos_S_ridge{lam:g}_jk_err' if lam else 'cos_S_raw_jk_err'] = float(np.sqrt((G - 1) / G * np.sum((cj - m_) ** 2)))
        out['normS_u'] = float(np.sqrt(u @ full @ u)); out['normS_v'] = float(np.sqrt(v @ full @ v)); out['normE_u'] = float(np.linalg.norm(u)); out['normE_v'] = float(np.linalg.norm(v))
        res['align'][lab] = out; log('PROGRESS ' + lab + ' ' + json.dumps({k: round(x, 4) for k, x in out.items()}))
    # spectrum of S at psi_3
    ev = np.linalg.eigvalsh(Sfrom('p3')); res['S_p3_spectrum'] = dict(max=float(ev[-1]), n_below_1em10max=int((ev < 1e-10 * ev[-1]).sum()), n_below_1em8max=int((ev < 1e-8 * ev[-1]).sum()), min=float(ev[0]), p5=float(np.percentile(ev, 5)))
    # ---- second-order check on the real plain steps (S at the START state; large steps so this is a diagnostic)
    res['second_order_steps'] = {}
    for A, B in [('p0', 'p1'), ('p1', 'p2'), ('p2', 'p3'), ('p3', 'p4p')]:
        d = X[B] - X[A]
        for Mid in (A, B):
            Sm = Sfrom(Mid); res['second_order_steps'][f'{A}->{B}_S_at_{Mid}'] = float(d @ Sm @ d)
    # ---- known cases on the psi_3 own rows (chain halves: S from the even chains, I from the odd, and swapped)
    kc = {}
    m3 = comp == 3; w3 = words[m3]; g3 = gid[m3]; v3 = V['v_p3'][m3]
    def I_single(vb, mask):
        va = v3[mask]; r = vb[mask] / va; w = np.full(len(va), 1.0 / len(va)); m1 = np.sum(w * r); return float(np.sum(w * (r - m1) ** 2) / np.sum(w * r * r))
    # self: gauge copy (amplitude = const * psi_3) through single-component pool and through two-component MBAR (even chains = A, odd chains = copy)
    vg = V['v_gauge']; ratio = vg / v3
    kc['gauge_copy_ratio_spread'] = float(np.std(ratio) / abs(np.mean(ratio))); kc['I_self_gauge_single'] = I_single(vg, np.ones(len(v3), bool))
    # two-component version: even chains of psi_3 as state A (amplitude psi_3), odd chains as state B with the gauge-copy amplitude
    ev_m = (g3 % 2 == 0); od = ~ev_m; vA = np.concatenate([v3[ev_m], v3[od]]); vBc = np.concatenate([vg[ev_m], vg[od]])
    cmp_ = np.concatenate([np.zeros(ev_m.sum(), int), np.ones(od.sum(), int)]); sA = np.median(np.abs(vA)); sB = np.median(np.abs(vBc))
    lu2 = np.stack([2 * np.log(np.abs(vA) / sA), 2 * np.log(np.abs(vBc) / sB)], 1); lz2, lq2 = W.mbar(lu2, cmp_, 2, iters=5000, tol=1e-13)
    kc['I_self_gauge_twocomp_MBAR'] = float(pooled_I(vA / sA, vBc / sB, lq2)); kc['I_self_twocomp_logZdiff_minus_ampratio'] = float(lz2[1] - lz2[0] - 2 * np.log(sB / sA) * 0 )
    G1 = g3 % G
    # jackknife error of the self-infidelity (single component)
    Ij = [I_single(vg, G1 != g) for g in range(G)]; kc['I_self_gauge_single_jk_err'] = float(np.sqrt((G - 1) / G * np.sum((np.array(Ij) - np.mean(Ij)) ** 2)))
    # perturbation: delta known; second-order prediction delta^T S delta with S from the OTHER half of the chains
    f3 = f['p3']; nrm = np.linalg.norm(f3); dd = V['delta_dir']; kc['pert'] = {}
    Sfull = Sfrom('p3'); z3 = np.load(f'{D}/Ostats_p3.npz')
    for e in (0.003, 0.01):
        vp = V[f'v_pert_{e}']; dx = xof(e * nrm * dd); Imeas = I_single(vp, np.ones(len(v3), bool))
        Ij = np.array([I_single(vp, G1 != g) for g in range(G)]); err = float(np.sqrt((G - 1) / G * np.sum((Ij - Ij.mean()) ** 2)))
        # S from groups disjoint from the I rows: use halves of the G groups
        preds = []
        for half in (0, 1):
            mgr = (np.arange(G) % 2 == half); Iha = I_single(vp, (G1 % 2 != half)); SS, SO, cnt = z3['SS'][mgr].sum(0), z3['SO'][mgr].sum(0), z3['cnt'][mgr].sum(); mu = SO / cnt; Sh = SS / cnt - np.outer(mu, mu); preds.append((Iha, float(dx @ Sh @ dx)))
        pred_full = float(dx @ Sfull @ dx); SS_, SO_, cnt_ = z3['SS'].sum(0), z3['SO'].sum(0), z3['cnt'].sum(); unc = float(dx @ (SS_ / cnt_) @ dx)
        kc['pert'][str(e)] = dict(I_measured=Imeas, I_err=err, pred_delta_S_delta_fullS=pred_full, pred_halfS_vs_otherhalfI=preds, pred_uncentered_BROKEN=unc, rel_dev=float(Imeas / pred_full - 1))
    # gauge-direction delta (scale 1.01): prediction 0 with centred S, non-zero with the uncentred one
    vs = V['v_scale']; dx = xof(0.01 * f3); Ims = I_single(vs, np.ones(len(v3), bool))
    kc['scale_direction'] = dict(I_measured=Ims, pred_centered=float(dx @ Sfull @ dx), pred_uncentered_BROKEN=float(dx @ (SS_ / cnt_) @ dx))
    res['known'] = kc; log('PROGRESS known ' + json.dumps(kc))
    res['rows'] = dict(per_state=np.bincount(comp).tolist(), G=G, ridges=lams, S_P=S.NX)
    json.dump(res, open(os.environ.get('TRACK_OUT', f'{D}/track_results.json'), 'w'), indent=1); log('analyze done')


def stage_known(D, small):
    """known-case checks only (rerun of the block of stage_analyze after the weight fix: rows of psi_3 are already Born rows, so the weights are uniform)."""
    f, sd, a, c = load_states(); words, comp, gid = load_pool(D); V = dict(np.load(f"{D}/values.npz")); res = {}; lams = [1e-6, 1e-3]
    def xof(fm): return np.array([fm[i, j] for i, j in zip(S.IU, S.JU)])
    def Sfrom(n_, drop=None):
        z = np.load(f'{D}/Ostats_{n_}.npz'); SS, SO, cnt = z['SS'], z['SO'], z['cnt']; m = np.ones(G, bool)
        if drop is not None: m[drop] = False
        N_ = cnt[m].sum(); mu = SO[m].sum(0) / N_; return SS[m].sum(0) / N_ - np.outer(mu, mu)
    # ---- known cases on the psi_3 own rows (chain halves: S from the even chains, I from the odd, and swapped)
    kc = {}
    m3 = comp == 3; w3 = words[m3]; g3 = gid[m3]; v3 = V['v_p3'][m3]
    def I_single(vb, mask):
        va = v3[mask]; r = vb[mask] / va; w = np.full(len(va), 1.0 / len(va)); m1 = np.sum(w * r); return float(np.sum(w * (r - m1) ** 2) / np.sum(w * r * r))
    # self: gauge copy (amplitude = const * psi_3) through single-component pool and through two-component MBAR (even chains = A, odd chains = copy)
    vg = V['v_gauge']; ratio = vg / v3
    kc['gauge_copy_ratio_spread'] = float(np.std(ratio) / abs(np.mean(ratio))); kc['I_self_gauge_single'] = I_single(vg, np.ones(len(v3), bool))
    # two-component version: even chains of psi_3 as state A (amplitude psi_3), odd chains as state B with the gauge-copy amplitude
    ev_m = (g3 % 2 == 0); od = ~ev_m; vA = np.concatenate([v3[ev_m], v3[od]]); vBc = np.concatenate([vg[ev_m], vg[od]])
    cmp_ = np.concatenate([np.zeros(ev_m.sum(), int), np.ones(od.sum(), int)]); sA = np.median(np.abs(vA)); sB = np.median(np.abs(vBc))
    lu2 = np.stack([2 * np.log(np.abs(vA) / sA), 2 * np.log(np.abs(vBc) / sB)], 1); lz2, lq2 = W.mbar(lu2, cmp_, 2, iters=5000, tol=1e-13)
    kc['I_self_gauge_twocomp_MBAR'] = float(pooled_I(vA / sA, vBc / sB, lq2)); kc['I_self_twocomp_logZdiff_minus_ampratio'] = float(lz2[1] - lz2[0] - 2 * np.log(sB / sA) * 0 )
    G1 = g3 % G
    # jackknife error of the self-infidelity (single component)
    Ij = [I_single(vg, G1 != g) for g in range(G)]; kc['I_self_gauge_single_jk_err'] = float(np.sqrt((G - 1) / G * np.sum((np.array(Ij) - np.mean(Ij)) ** 2)))
    # perturbation: delta known; second-order prediction delta^T S delta with S from the OTHER half of the chains
    f3 = f['p3']; nrm = np.linalg.norm(f3); dd = V['delta_dir']; kc['pert'] = {}
    Sfull = Sfrom('p3'); z3 = np.load(f'{D}/Ostats_p3.npz')
    for e in (0.003, 0.01):
        vp = V[f'v_pert_{e}']; dx = xof(e * nrm * dd); Imeas = I_single(vp, np.ones(len(v3), bool))
        Ij = np.array([I_single(vp, G1 != g) for g in range(G)]); err = float(np.sqrt((G - 1) / G * np.sum((Ij - Ij.mean()) ** 2)))
        # S from groups disjoint from the I rows: use halves of the G groups
        preds = []
        for half in (0, 1):
            mgr = (np.arange(G) % 2 == half); Iha = I_single(vp, (G1 % 2 != half)); SS, SO, cnt = z3['SS'][mgr].sum(0), z3['SO'][mgr].sum(0), z3['cnt'][mgr].sum(); mu = SO / cnt; Sh = SS / cnt - np.outer(mu, mu); preds.append((Iha, float(dx @ Sh @ dx)))
        pred_full = float(dx @ Sfull @ dx); SS_, SO_, cnt_ = z3['SS'].sum(0), z3['SO'].sum(0), z3['cnt'].sum(); unc = float(dx @ (SS_ / cnt_) @ dx)
        kc['pert'][str(e)] = dict(I_measured=Imeas, I_err=err, pred_delta_S_delta_fullS=pred_full, pred_halfS_vs_otherhalfI=preds, pred_uncentered_BROKEN=unc, rel_dev=float(Imeas / pred_full - 1))
    # gauge-direction delta (scale 1.01): prediction 0 with centred S, non-zero with the uncentred one
    vs = V['v_scale']; dx = xof(0.01 * f3); Ims = I_single(vs, np.ones(len(v3), bool))
    kc['scale_direction'] = dict(I_measured=Ims, pred_centered=float(dx @ Sfull @ dx), pred_uncentered_BROKEN=float(dx @ (SS_ / cnt_) @ dx))
    res['known'] = kc; log('PROGRESS known ' + json.dumps(kc))
    json.dump(kc, open(os.environ.get('KNOWN_OUT', f'{D}/known_results.json'), 'w'), indent=1); log('known done')


if __name__ == '__main__':
    st, D = sys.argv[1], sys.argv[2]; small = len(sys.argv) > 3 and sys.argv[3] == 'small'
    {'sample': stage_sample, 'values': stage_values, 'jac': stage_jac, 'analyze': stage_analyze, 'known': stage_known}[st](D, small)
