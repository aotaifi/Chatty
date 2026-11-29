"""rangelimit_onehop_r2.py: MANY ROUNDS WITH INPUTS FIXED AT A_0's ONE HOP, data rung (STORAGE_PROBLEM.md). CPU.
usage: python3 rangelimit_onehop_r2.py OUTDIR [NCHUNK_SMOKE]
Conventions of rangelimit_onehop.py (sha 6dca28cc): same D-norm (blocked pairs, w = n_x 0.5 HW_k p_x p_y), same 5 contiguous orbit-block folds, same
eps^2 = min D(R-T,R-T)/D(T,T), same scaled lstsq Gram fit, one-hop features of A_0 only: l (feat col 0), fJA (col 1), lnA (col 3), VsKA (onehop/vska.npy);
standardisation by the round-1 weights n p^2 (as onehop.json; conditioning only).
Two targets in one pass over the pairs, each with its own weights:
  KNOWN CASE  u  = rstar - m  (round-1 FN state), weights p   (rangelimit_6x6/p.npy)     -> must give (b) 0.0133 / 0.0137, cubic 0.0105 / 0.0106
  ROUND 2     U2 = lA_2 - lnA_0 (rounds23/lA_2.npy), weights p_2 (rounds23/p_2.npy = FN state of s2 G_2, rounds.json round 2)
Fits of U2: (b2) a l + c fJA ; (c) cubic (l,fJA,lnA,VsKA) 35 par ; R_1 = 0.94055 l + 0.71996 fJA unchanged (onehop.json (b) coefs); controls random xi, R = U2.
Writes OUTDIR/onehop_r2.json, gram_r2.npz, tables/t_c2.npy (lnA0 + cubic fit of U2), tables/t_R1.npy (lnA0 + R_1)."""
import os, sys, json, time, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
OUT = sys.argv[1]; SMOKE = int(sys.argv[2]) if len(sys.argv) > 2 else 0
os.makedirs(OUT + '/tables', exist_ok=True); T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
RL = '/scratch/a/A.Otaifi/ansatz_runs/rangelimit_6x6'; R23 = RL + '/rounds23'
A0 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
OJ = json.load(open(f'{RL}/onehop/onehop.json')); assert OJ['A0'] == A0
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n); assert n.sum() == 9075135300
lA0 = np.load(A0).astype(np.float64); lA2 = np.load(f'{R23}/lA_2.npy').astype(np.float64); assert lA2.shape == (D,) and np.isfinite(lA2).all()
p1 = np.load(f'{RL}/p.npy'); p2 = np.load(f'{R23}/p_2.npy'); lp1 = np.log(p1); lp2 = np.log(p2)
assert abs((n * p1 * p1).sum() - 1) < 1e-9 and abs((n * p2 * p2).sum() - 1) < 1e-9
u1 = np.load(f'{RL}/rstar.npy') - OJ['m']; U2 = lA2 - lA0
F5 = np.load(f'{RL}/features/feat.npy'); assert F5.shape == (D, 5) and np.isfinite(F5).all() and np.array_equal(F5[:, 3].astype(np.float64), lA0)
vska = np.load(f'{RL}/onehop/vska.npy'); assert vska.shape == (D,) and np.isfinite(vska).all()
F4 = np.stack([F5[:, 0], F5[:, 1], F5[:, 3], vska], 1).astype(np.float64)    # l, fJA, lnA, VsKA
wv = n * p1 * p1; mu = (wv[:, None] * F4).sum(0); sd = np.sqrt((wv[:, None] * (F4 - mu) ** 2).sum(0)); Z = (F4 - mu) / sd
assert np.allclose(mu, np.array(OJ['standardise']['mu'])[[0, 1, 3, 5]], rtol=1e-6, atol=1e-9) and np.allclose(sd, np.array(OJ['standardise']['sd'])[[0, 1, 3, 5]], rtol=1e-6)
cb = OJ['fits']['(b) a l + c fJA']['coef']; R1 = cb[0] * F4[:, 0] + cb[1] * F4[:, 1]
res = dict(host=os.uname().nodename, smoke=SMOKE, A0=A0, lA2=f'{R23}/lA_2.npy', p_round1=f'{RL}/p.npy', p_round2=f'{R23}/p_2.npy', R1_coef=cb)
RJ = f'{OUT}/onehop_r2.json'
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ, 'w'), indent=1, default=float)
MONO = [()] + [c for d in (1, 2, 3) for c in itertools.combinations_with_replacement(range(4), d)]; NM = len(MONO); assert NM == 35
def poly(Zi):
    out = np.empty((Zi.shape[0], NM))
    for j, c in enumerate(MONO): out[:, j] = np.prod(Zi[:, list(c)], 1) if c else 1.0
    return out
xi = np.random.default_rng(4242).standard_normal(D)
IL, IJA, IU1, IXI, IU2, IR1 = NM, NM + 1, NM + 2, NM + 3, NM + 4, NM + 5; NC = NM + 6
def cols(ix): return np.concatenate([poly(Z[ix]), F4[ix][:, [0, 1]], u1[ix, None], xi[ix, None], U2[ix, None], R1[ix, None]], 1)
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; RS = 32768
NCH = SMOKE if SMOKE else (D + RS - 1) // RS; DMAX = min(D, NCH * RS)
NF = 5; fold_of = np.minimum((np.arange(D) * NF) // D, NF - 1)
Gk1 = np.zeros((NF, NC, NC)); Gk2 = np.zeros((NF, NC, NC)); npair = 0
for i0 in range(0, DMAX, RS):
    i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
    blk = va & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(blk); x = rr + i0; y = tt[rr, kk]; npair += x.size
    w1 = n[x] * 0.5 * HW[kk] * np.exp(lp1[x] + lp1[y]); w2 = n[x] * 0.5 * HW[kk] * np.exp(lp2[x] + lp2[y])
    dC = cols(np.arange(i0, i1))[rr] - cols(y); fx = fold_of[i0:i1][rr]
    for f in np.unique(fx):
        mk = fx == f; A = dC[mk]; Gk1[f] += A.T @ (w1[mk, None] * A); Gk2[f] += A.T @ (w2[mk, None] * A)
    if (i0 // RS) % 50 == 0: log(f'gram {i1}/{D}')
np.savez(f'{OUT}/gram_r2.npz', Gk1=Gk1, Gk2=Gk2, npair=npair); G1 = Gk1.sum(0); G2 = Gk2.sum(0)
res['gram'] = dict(npair=npair, D_u1u1_w1=G1[IU1, IU1], D_U2U2_w2=G2[IU2, IU2], D_U2U2_w1=G1[IU2, IU2], D_u1u1_w2=G2[IU1, IU1]); log(f"gram {res['gram']}"); dump()
def fit(Gm, idx, ti):
    Gs = Gm[np.ix_(idx, idx)]; bb = Gm[idx, ti]; sc = np.sqrt(np.diag(Gs)); sc[sc == 0] = 1
    return np.linalg.lstsq(Gs / np.outer(sc, sc), bb / sc, rcond=1e-12)[0] / sc
def eps2(Gm, idx, ti, c): return float((c @ Gm[np.ix_(idx, idx)] @ c - 2 * c @ Gm[idx, ti] + Gm[ti, ti]) / Gm[ti, ti])
def cvfit(Gk, idx, ti):
    G = Gk.sum(0); num = den = 0.0
    for k in range(NF):
        ck = fit(G - Gk[k], idx, ti); num += ck @ Gk[k][np.ix_(idx, idx)] @ ck - 2 * ck @ Gk[k][idx, ti] + Gk[k][ti, ti]; den += Gk[k][ti, ti]
    return float(num / den)
ALL35 = list(range(NM)); coefs = {}
def run(name, Gk, idx, ti):
    G = Gk.sum(0); c = fit(G, idx, ti); coefs[name] = (c, idx)
    res['fits'][name] = dict(eps2_in=eps2(G, idx, ti, c), eps2_cv=cvfit(Gk, idx, ti), n_par=len(idx), coef=c.tolist() if len(c) <= 3 else None)
    log(f"{name}: eps2 in {res['fits'][name]['eps2_in']:.5f} cv {res['fits'][name]['eps2_cv']:.5f} n_par {len(idx)} coef {np.round(c, 5).tolist() if len(c) <= 3 else '-'}")
res['fits'] = {}
run('KNOWN u1 (b) a l + c fJA', Gk1, [IL, IJA], IU1); run('KNOWN u1 (c) cubic one-hop', Gk1, ALL35, IU1); run('KNOWN u1 (e) random xi', Gk1, [IXI], IU1)
run('KNOWN u1 R = u1', Gk1, [IU1], IU1)
run('U2 (b2) a l + c fJA', Gk2, [IL, IJA], IU2); run('U2 (c) cubic one-hop 35 par', Gk2, ALL35, IU2); run('U2 (e) random xi', Gk2, [IXI], IU2); run('U2 R = U2', Gk2, [IU2], IU2)
# R_1 unchanged (no fit): eps2 = D(R1-U2)/D(U2) from the Gram, weights p_2; also with the round-1 weights
res['R1_unchanged_vs_U2'] = dict(eps2_w2=float((G2[IR1, IR1] - 2 * G2[IR1, IU2] + G2[IU2, IU2]) / G2[IU2, IU2]), eps2_w1=float((G1[IR1, IR1] - 2 * G1[IR1, IU2] + G1[IU2, IU2]) / G1[IU2, IU2]))
res['R1_vs_u1_check'] = float((G1[IR1, IR1] - 2 * G1[IR1, IU1] + G1[IU1, IU1]) / G1[IU1, IU1]); log(f"R1 unchanged: {res['R1_unchanged_vs_U2']}, vs u1 {res['R1_vs_u1_check']}")
# cross check, U2 under round-1 weights (sensitivity, not the rule)
res['U2_fits_under_round1_weights'] = {'(b2)': eps2(G1, [IL, IJA], IU2, fit(G1, [IL, IJA], IU2)), '(c)': eps2(G1, ALL35, IU2, fit(G1, ALL35, IU2))}; dump()
# fitted tables and direct pass (independent of the Gram)
cb2 = coefs['U2 (b2) a l + c fJA'][0]; cc2 = coefs['U2 (c) cubic one-hop 35 par'][0]; cc1 = coefs['KNOWN u1 (c) cubic one-hop'][0]; cb1 = coefs['KNOWN u1 (b) a l + c fJA'][0]; cx2 = coefs['U2 (e) random xi'][0][0]
Rc2 = np.empty(D); Rc1 = np.empty(D)
for i0 in range(0, D, RS * 8):
    i1 = min(D, i0 + RS * 8); P = poly(Z[i0:i1]); Rc2[i0:i1] = P @ cc2; Rc1[i0:i1] = P @ cc1
Rb2 = cb2[0] * F4[:, 0] + cb2[1] * F4[:, 1]; Rb1 = cb1[0] * F4[:, 0] + cb1[1] * F4[:, 1]
if not SMOKE:
    np.save(f'{OUT}/tables/t_c2.npy', lA0 + Rc2); np.save(f'{OUT}/tables/t_R1.npy', lA0 + R1)
ec = {'U2:(b2)': (Rb2 - U2, 2), 'U2:(c)': (Rc2 - U2, 2), 'U2:R_1': (R1 - U2, 2), 'U2:xi': (cx2 * xi - U2, 2), 'U2:R=0': (-U2, 2), 'U2:(c)@w1': (Rc2 - U2, 1),
      'u1:(b)': (Rb1 - u1, 1), 'u1:(c)': (Rc1 - u1, 1)}
tg = {1: u1, 2: U2}; Dee = np.zeros(len(ec)); Dtt = {1: 0.0, 2: 0.0}
for i0 in range(0, DMAX, RS):
    i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
    blk = va & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(blk); x = rr + i0; y = tt[rr, kk]
    W = {1: n[x] * 0.5 * HW[kk] * np.exp(lp1[x] + lp1[y]), 2: n[x] * 0.5 * HW[kk] * np.exp(lp2[x] + lp2[y])}
    for q in (1, 2): d = tg[q][x] - tg[q][y]; Dtt[q] += (W[q] * d * d).sum()
    for j, (e, q) in enumerate(ec.values()): d = e[x] - e[y]; Dee[j] += (W[q] * d * d).sum()
res['direct'] = {k: float(Dee[j] / Dtt[ec[k][1]]) for j, k in enumerate(ec)}; log(f"direct {res['direct']}")
res['status'] = 'DONE'; dump(); log('DONE')
