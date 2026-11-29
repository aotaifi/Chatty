"""pool_s_ess.py: bond / configuration ESS per decade -2..-9 of a short pool8 draw of the retrained base B_0' = s306 ('simple'), under the base's own sign sgn Re[w psi] (w = -1; Im ln psi = 0 mod pi to rounding),
and the projection of the draws and core-h needed for bond ESS >= 3 P per decade (P = 18466, the two-PP model's parameter count; 3P = 55398).
usage: python pool_s_ess.py RUND OUT.json [--nt 6] [--boot 200]      RUND/draw/out_T.npz (pool_x_task draws, rungs 1/.5/.25), RUND/fj/fj_T.npz (pool_x2_fjtask rows of decades -2..-9).
Definitions as pool_x2_ess.py / ess_lib.decade_ess: decade d = floor((2 lnB - med) / ln 10), med = the median of 2 lnB over the beta = 1 rung of THIS draw; w_in = band-uniform pool_weights rule (b2_prep.pool_weights_med),
rho_k = W^B_x exp[c (f_J(y_k) - f_J(x))] (c = 4), root weight w_in mean_k rho, Kish ESS.  Rows outside the labelled decades carry rho = 0 (not used for these decades).
Projection: bond ESS(d) vs the number of draws m is linear (pool_x2 stage 1); slope per draw from nested prefixes (25/50/75/100 % of the time blocks of every task); m* = 3P / slope; the bootstrap is over the 4 T chains."""
import sys, os, json, argparse, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault('GFMC_M1_CODE', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/addon_10x10/m1_code')
import pool_fit as PF, b2_prep as B2
ap = argparse.ArgumentParser(); ap.add_argument('rund'); ap.add_argument('out'); ap.add_argument('--nt', type=int, default=6); ap.add_argument('--boot', type=int, default=100)
ap.add_argument('--lo', type=int, default=-9); ap.add_argument('--hi', type=int, default=-2); a = ap.parse_args()
C = 4.0; P = 18466; TARGET = 3.0 * P; BETAS = [1.0, 0.5, 0.25]; DECS = list(range(a.hi, a.lo - 1, -1)); LN10 = np.log(10.0)
T = []
for t in range(1, a.nt + 1):
    z = np.load(f'{a.rund}/draw/out_{t}.npz'); f = np.load(f'{a.rund}/fj/fj_{t}.npz'); assert int(z['final']) == 1 and int(f['final']) == 1 and len(f['idx']) == int(f['n_sel']), t
    T.append(dict(z=z, f=f))
med = float(T[0]['f']['med']); assert all(abs(float(t['f']['med']) - med) < 1e-12 for t in T)
S_per_rung = [len(t['z']['words']) // 3 for t in T]


def build(frac):
    """rows of every task with time block < frac x (blocks); returns concatenated arrays; rho filled for labelled rows."""
    L, CH, RHO, CHN, TB = [], [], [], [], []
    for t in T:
        z, f = t['z'], t['f']; n = len(z['lnB']); E = int(z['E']); S = np.asarray(z['S']); nb = int(S.max()) // E; mb = int(np.ceil(frac * nb)); lnB = z['lnB']; beta = z['beta']
        rung = np.full(n, -1); [rung.__setitem__(np.abs(beta - b) < 1e-12, q) for q, b in enumerate(BETAS)]
        row = np.concatenate([np.arange(int(s)) for s in S]); tb = row // E; keep = tb < mb
        rho = np.zeros((n, f['fy'].shape[1])); ix = f['idx']
        fx = f['fx']; fy = f['fy']; fxv = np.where(np.isfinite(fx), fx, 0.0); fyv = np.where(np.isfinite(fy), fy, 0.0)
        rr = np.where((f['nblk'] > 0)[:, None], f['WB'][:, None] * np.exp(C * (fyv - fxv[:, None])), 0.0); rho[ix] = rr
        chain = int(z['task']) * E + row % E
        L.append(lnB[keep]); CH.append(rung[keep]); RHO.append(rho[keep]); CHN.append(chain[keep]); TB.append(tb[keep])
    return dict(lnB=np.concatenate(L), rung=np.concatenate(CH), rho=np.concatenate(RHO), chain=np.concatenate(CHN))


def ess(B, sel=None):
    s = np.ones(len(B['lnB']), bool) if sel is None else sel
    lnB, rung, rho = B['lnB'][s], B['rung'][s], B['rho'][s]
    pw = B2.pool_weights_med(lnB, rung, BETAS, DECS, rho, np.arange(len(lnB)), ho_fn=lambda _: np.zeros(len(lnB), bool), med=med)
    dec, w_in = pw['dec'], pw['w_in']; r = rho.mean(1); out = {}
    for d in DECS:
        m = dec == d; wx = w_in[m]; wr = (w_in * r)[m]
        k = lambda w: float(np.sum(w) ** 2 / np.sum(w * w)) if w.size and np.sum(w * w) > 0 else 0.0
        out[d] = dict(n=int(m.sum()), n_beta=[int((m & (rung == q)).sum()) for q in range(3)], config_ess=k(wx), bond_ess=k(wr))
    return out


res = dict(nt=a.nt, P=P, target_3P=TARGET, med2lnB=med, draws_per_rung_per_task=S_per_rung, E=int(T[0]['z']['E']), thin=[int(t['z']['thin']) for t in T], c=C, subsets=[])
for frac in (0.25, 0.5, 0.75, 1.0):
    B = build(frac); e = ess(B); res['subsets'].append(dict(frac=frac, n_entries=int(len(B['lnB'])), draws_per_rung=int(len(B['lnB']) // 3), decades=e))
    print('frac %.2f draws/rung %d' % (frac, len(B['lnB']) // 3), {d: (v['n'], round(v['config_ess']), round(v['bond_ess'])) for d, v in e.items()}, flush=True)
Bf = build(1.0)
# slope per draw (per rung-draw: m = draws at EACH rung) by least squares through the origin on the four nested prefixes
proj = {}
for d in DECS:
    m = np.array([s['draws_per_rung'] for s in res['subsets']], float); y = np.array([s['decades'][d]['bond_ess'] for s in res['subsets']], float)
    sl = float(np.sum(m * y) / np.sum(m * m)) if y.max() > 0 else 0.0; res.setdefault('slope', {})[d] = sl
# bootstrap over the chains (T chains): resample chains, recompute full-set ESS
rng = np.random.default_rng(1); chains = np.unique(Bf['chain']); BS = {d: [] for d in DECS}; order = np.argsort(Bf['chain'], kind='stable'); cs = Bf['chain'][order]
st = np.searchsorted(cs, chains); en = np.searchsorted(cs, chains, side='right')
for b in range(a.boot):
    pick = rng.integers(0, len(chains), len(chains)); sel = np.concatenate([order[st[c]:en[c]] for c in pick]); Bb = {k: v[sel] for k, v in Bf.items()}
    e = ess(Bb); [BS[d].append(e[d]['bond_ess'] / len(sel) * 3) for d in DECS]
mfull = res['subsets'][-1]['draws_per_rung']
for d in DECS:
    sl = res['slope'][d]; x = np.array(BS[d]); sd = float(np.std(x)); mean_rate = sl
    mstar = TARGET / sl if sl > 0 else float('inf')
    proj[d] = dict(bond_ess_at_full=res['subsets'][-1]['decades'][d]['bond_ess'], slope_bondESS_per_draw_per_rung=sl, boot_sd_of_rate_frac=(sd / np.mean(x) if np.mean(x) > 0 else None),
                   draws_per_rung_for_3P=mstar)
res['projection'] = proj; res['max_draws_per_rung_for_3P'] = max(v['draws_per_rung_for_3P'] for v in proj.values()); res['worst_decade'] = max(proj, key=lambda d: proj[d]['draws_per_rung_for_3P'])
# registered comparison: stage-1 rb8_prod rates (pool_x2/ess/ess_stage1.json, single rung 0.25): bond ESS per draw at -7 / -8 / -9 = 0.0405 / 0.0305 / 0.0191
res['rb8_prod_stage1_rate_per_draw_beta025'] = {-7: 0.040450658789099925, -8: 0.03048187568686607, -9: 0.01913585485473386}
json.dump(res, open(a.out, 'w'), indent=1, default=float)
print('PROJECTION', json.dumps({d: (round(v['bond_ess_at_full']), round(v['slope_bondESS_per_draw_per_rung'], 4), v['draws_per_rung_for_3P']) for d, v in proj.items()}, default=float))
print('POOLSIZE: draws per rung for bond ESS >= 3P = %.3e at the worst decade %s' % (res['max_draws_per_rung_for_3P'], res['worst_decade']))
