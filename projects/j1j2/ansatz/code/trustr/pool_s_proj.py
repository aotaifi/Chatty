"""pool_s_proj.py: deep-decade (-9, -8) bond-ESS sizing of the beta-0.25-only expansion from the first NT tasks of the s306 x3 pool (3 rungs 1/.5/.25) with f_J labels (K = 2, c = 4, sgn Re[w psi], w = -1).
usage: python pool_s_proj.py DRAWFMT FJFMT NT OUT.json [--med -78.4616959545097 --boot 100 --m3 450080 --target 55398 --core_h_x3 806 --core_h_per_1000_exp 0.39 --ceiling 1200]
 DRAWFMT / FJFMT: paths with %T (x3/out_%T.npz, ess10/fj/fj_%T.npz).  Per decade d in (-9, -8):
 (A) 3-rung bond ESS (pool_weights_med, band-uniform; rho = W^B exp[c (f_J(y) - f_J(x))] mean over the K partners) on nested prefixes of the time blocks (fractions .1 .2 .35 .5 .75 1) of every task; m = draws per rung;
     fit ESS = a m^g (log-log, least squares) -> g (g = 1: linear).  Extrapolated to the full x3 pool (m3 per rung) with the fitted g and, as the pessimistic bound, with g = 1 from the last point.
 (B) beta-0.25-only bond ESS (single rung, w_in prop exp(-2 beta lnB) inside the decade, pool_x2_ess.fast) on the same prefixes: ESS_e = a_e m^g_e.
 (C) expansion size m_e (beta-.25 draws) with ESS_x3(m3) + ESS_e(m_e) >= target (Kish ESS of the two sets additive: approximation, stated as in pool_x2), for the fitted exponents and for g = g_e = 1;
     core-h = core_h_x3 + m_e/1000 x core_h_per_1000_exp; verdict FIT iff <= ceiling.  Bootstrap over the 4 NT chains for the 1-sigma spread of m_e."""
import sys, os, json, math, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault('GFMC_M1_CODE', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/addon_10x10/m1_code')
import b2_prep as B2
ap = argparse.ArgumentParser(); ap.add_argument('drawfmt'); ap.add_argument('fjfmt'); ap.add_argument('nt', type=int); ap.add_argument('out')
ap.add_argument('--med', type=float, default=-78.4616959545097); ap.add_argument('--boot', type=int, default=100); ap.add_argument('--m3', type=float, default=450080.0); ap.add_argument('--target', type=float, default=55398.0)
ap.add_argument('--core_h_x3', type=float, default=806.0); ap.add_argument('--core_h_per_1000_exp', type=float, default=0.39); ap.add_argument('--ceiling', type=float, default=1200.0)
ap.add_argument('--decs', default='-9,-8'); a = ap.parse_args()
C = 4.0; BETAS = [1.0, 0.5, 0.25]; DECS = [int(x) for x in a.decs.split(',')]; FR = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
T = []
for t in range(1, a.nt + 1):
    z = np.load(a.drawfmt.replace('%T', str(t))); f = np.load(a.fjfmt.replace('%T', str(t))); assert int(z['final']) == 1 and int(f['final']) == 1 and len(f['idx']) == int(f['n_sel']), t
    assert abs(float(f['med']) - a.med) < 1e-9; T.append((z, f))


def build(frac, chains=None):
    L, RG, RHO, CH = [], [], [], []
    for z, f in T:
        n = len(z['lnB']); E = int(z['E']); S = np.asarray(z['S']); nb = int(S.max()) // E; mb = int(math.ceil(frac * nb)); beta = z['beta']
        rung = np.full(n, -1); [rung.__setitem__(np.abs(beta - b) < 1e-12, q) for q, b in enumerate(BETAS)]
        row = np.concatenate([np.arange(int(s)) for s in S]); keep = (row // E) < mb
        fx = np.where(np.isfinite(f['fx']), f['fx'], 0.0); fy = np.where(np.isfinite(f['fy']), f['fy'], 0.0)
        rr = np.where((f['nblk'] > 0)[:, None], f['WB'][:, None] * np.exp(C * (fy - fx[:, None])), 0.0); rho = np.zeros((n, rr.shape[1])); rho[f['idx']] = rr
        L.append(z['lnB'][keep]); RG.append(rung[keep]); RHO.append(rho[keep]); CH.append((int(z['task']) * E + row % E)[keep])
    B = dict(lnB=np.concatenate(L), rung=np.concatenate(RG), rho=np.concatenate(RHO), chain=np.concatenate(CH))
    if chains is not None:
        o = np.argsort(B['chain'], kind='stable'); cs = B['chain'][o]; st = np.searchsorted(cs, np.unique(B['chain'])); en = np.searchsorted(cs, np.unique(B['chain']), side='right')
        sel = np.concatenate([o[st[c]:en[c]] for c in chains]); B = {k: v[sel] for k, v in B.items()}
    return B


def kish(w): return float(np.sum(w) ** 2 / np.sum(w * w)) if w.size and np.sum(w * w) > 0 else 0.0


def ess3(B):
    pw = B2.pool_weights_med(B['lnB'], B['rung'], BETAS, DECS, B['rho'], np.arange(len(B['lnB'])), ho_fn=lambda _: np.zeros(len(B['lnB']), bool), med=a.med)
    r = B['rho'].mean(1); return {d: kish((pw['w_in'] * r)[pw['dec'] == d]) for d in DECS}


def ess1(B):
    dec = np.floor((2 * B['lnB'] - a.med) / math.log(10.0)); r = B['rho'].mean(1); out = {}
    for d in DECS:
        m = (dec == d) & (B['rung'] == 2)
        if m.sum() == 0: out[d] = 0.0; continue
        lw = -2 * 0.25 * B['lnB'][m]; w = np.exp(lw - lw.max()); w /= w.sum(); out[d] = kish(w * r[m])
    return out


def fitpow(m, y):
    m = np.asarray(m, float); y = np.asarray(y, float); ok = y > 0
    if ok.sum() < 3: return float('nan'), float('nan')
    g, la = np.polyfit(np.log(m[ok]), np.log(y[ok]), 1); return float(np.exp(la)), float(g)


def need(a3, g3, ae, ge, m3, target, lin):
    e3 = a3 * m3 ** g3 if not lin else None
    return e3


def size(rows, lin_last):
    """rows: list of (m, ess3[d], ess1[d]) -> per decade dict."""
    out = {}
    for d in DECS:
        m = [r[0] for r in rows]; y3 = [r[1][d] for r in rows]; y1 = [r[2][d] for r in rows]
        a3, g3 = fitpow(m, y3); ae, ge = fitpow(m, y1)
        e3_fit = a3 * a.m3 ** g3; e3_lin = y3[-1] / m[-1] * a.m3                                  # pessimistic: linear from the last point
        res = dict(m_last=m[-1], ess3_last=y3[-1], ess1_last=y1[-1], g3=g3, ge=ge, ess3_at_m3_fitted=e3_fit, ess3_at_m3_linear=e3_lin)
        for tag, e3, g_e, a_e in (('fitted', e3_fit, ge, ae), ('linear', e3_lin, 1.0, y1[-1] / m[-1])):
            rem = a.target - e3
            me = 0.0 if rem <= 0 else (rem / a_e) ** (1.0 / g_e)
            res[tag] = dict(remaining_ess=rem, m_e=me, core_h_total=a.core_h_x3 + me / 1000.0 * a.core_h_per_1000_exp)
        out[d] = res
    return out


rows = []
for fr in FR:
    B = build(fr); rows.append((int(np.sum(B['rung'] == 2)), ess3(B), ess1(B))); print('frac', fr, 'm/rung', rows[-1][0], {d: (round(rows[-1][1][d]), round(rows[-1][2][d])) for d in DECS}, flush=True)
res = dict(nt=a.nt, med=a.med, target=a.target, m3=a.m3, decades=DECS, prefix_rows=[dict(m_per_rung=m, ess3=e3, ess_beta025_only=e1) for m, e3, e1 in rows], sizing=size(rows, None))
chains = np.unique(build(1.0)['chain']); rng = np.random.default_rng(5); boot = {d: {'fitted': [], 'linear': []} for d in DECS}
for b in range(a.boot):
    pick = rng.integers(0, len(chains), len(chains)); rb = []
    for fr in FR: B = build(fr, pick); rb.append((int(np.sum(B['rung'] == 2)), ess3(B), ess1(B)))
    s = size(rb, None)
    for d in DECS:
        for tag in ('fitted', 'linear'): boot[d][tag].append(s[d][tag]['m_e'])
for d in DECS:
    for tag in ('fitted', 'linear'): x = np.array(boot[d][tag]); res['sizing'][d][tag]['m_e_boot_16_50_84'] = [float(np.percentile(x, q)) for q in (16, 50, 84)]
worst = {tag: max(DECS, key=lambda d: res['sizing'][d][tag]['m_e']) for tag in ('fitted', 'linear')}
res['worst_decade'] = worst; res['m_e_needed'] = {tag: res['sizing'][worst[tag]][tag]['m_e'] for tag in worst}; res['core_h_total'] = {tag: res['sizing'][worst[tag]][tag]['core_h_total'] for tag in worst}
res['ceiling'] = a.ceiling; res['within_ceiling'] = {tag: bool(res['core_h_total'][tag] <= a.ceiling) for tag in worst}
res['summary'] = ('expansion beta-.25 draws for bond ESS >= %d at %s: fitted-exponent %.3e (total %.0f core-h), linear %.3e (%.0f core-h); ceiling %.0f' %
                  (a.target, DECS, res['m_e_needed']['fitted'], res['core_h_total']['fitted'], res['m_e_needed']['linear'], res['core_h_total']['linear'], a.ceiling))
json.dump(res, open(a.out, 'w'), indent=1, default=float); print(res['summary']); print(json.dumps({d: {t: {k: v for k, v in res['sizing'][d][t].items()} for t in ('fitted', 'linear')} for d in DECS}, default=float)[:1500])
