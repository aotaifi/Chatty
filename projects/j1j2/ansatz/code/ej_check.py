"""ej_check.py: known cases for the EJ arms (STORAGE_PROBLEM.md 'EXACT f_J-ONLY ROUND (EJ)') + the B1 (grade_pp) magnitude check.  usage: ej_check.py POOL_S2B_NPZ NCONF OUTJSON
(a) EJ0 (c = 0) == P0 guide: values (sign, log|psi|) and rows (rate, d_FN)  [bar 1e-12]
(b) EJ4 ln|guide| == pool_s2b stored lnT_x on NCONF rows (half random, half decades <= -5)  [bar 1e-9]; broken c -> -c must fail; also EJ13 vs the c = 1.3 relabel of the same f_J (internal: lnT_x - Re lnB = c f_J-capped)
(c) B1 via grade_pp.build_guide == grade_bare.build_guide('B1') magnitudes: rows (rate, d_FN), last 2 Re lnB  [bar 1e-10]; broken (sign dropped) must fail."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import grade_hl as GH, gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL, grade_pp as GP, grade_bare as GB
pool, nconf, outj = sys.argv[1], int(sys.argv[2]), sys.argv[3]
unpack = lambda w: (((np.asarray(w, np.uint64)[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.int8) * 2 - 1)
z = np.load(pool); rng = np.random.default_rng(5); n = len(z['x'])
ir = rng.choice(n, nconf // 2, replace=False); tail = np.nonzero(z['dec'] <= -5)[0]; it = rng.choice(tail, nconf - nconf // 2, replace=False); idx = np.concatenate([ir, it])
X = unpack(z['x'][idx]); Xf = X.astype(np.float64); lnT = z['lnT_x'][idx]; WCH = int(os.environ.get('S1_WCHUNK', 32)); res = {}
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
mk = lambda **kw: G2.P1Guide(p0, al, E, w, chunk=WCH, **kw)
# (a)
g0 = mk(mode='EJ0'); gP = mk(mode='P0'); v0 = g0.values(Xf); vP = gP.values(Xf); r0, d0 = g0.rows(X); rP, dP = gP.rows(X)
res['a'] = dict(n=len(X), max_dlogabs=float(np.max(np.abs(v0['logabs'] - vP['logabs']))), n_sign_diff=int(np.sum(v0['sign'] != vP['sign'])), max_rate=float(np.max(np.abs(r0 - rP))),
                max_rate_rel=float(np.max(np.abs(r0 - rP) / np.maximum(np.abs(rP), 1e-300))), max_dFN=float(np.max(np.abs(d0 - dP))), scale_dFN=float(np.max(np.abs(dP))))
print('(a)', res['a'], flush=True)
# (b)
g4 = mk(mode='EJ4'); v4 = g4.values(Xf); gb = mk(mode='EJ4', broken='c_flip'); vb = gb.values(Xf)
fin = np.isfinite(lnT); add4 = v4['logabs'] - v4['lnB'].real
res['b'] = dict(n=len(X), n_node_rows=int(np.sum(add4 < -60)), max_abs_diff=float(np.max(np.abs(v4['logabs'] - lnT))), max_abs_diff_broken_cflip=float(np.max(np.abs(vb['logabs'] - lnT))),
                lnT_range=[float(lnT.min()), float(lnT.max())], max_abs_add=float(np.max(np.abs(add4[add4 > -60]))), n_capped=int(np.sum(np.abs(add4[add4 > -60]) > 4.0 * 1.22 - 1e-9)),
                stored_lnB_x_vs_lemma_max=float(np.max(np.abs(z['lnB_x'][idx] - v4['lnB'].real))))
# EJ13: add scales as c for uncapped, capped at 1.3 x 1.22
g13 = mk(mode='EJ13'); v13 = g13.values(Xf); a13 = v13['logabs'] - v13['lnB'].real; m = (add4 > -60) & (np.abs(add4) < 4.0 * 1.22 - 1e-9)
res['b13'] = dict(max_dev_from_scaled_add=float(np.max(np.abs(a13[m] - 1.3 / 4.0 * add4[m]))), n_uncapped=int(m.sum()), max_abs_add=float(np.max(np.abs(a13[a13 > -60]))), cap=1.3 * 1.22)
# EJ4 rows consistent with values
Xs = X[:6]; rate, d = g4.rows(Xs); anti = Xs[:, g4.BI] != Xs[:, g4.BJ]; wi, bi = np.nonzero(anti)
Y = Xs[wi].astype(np.float64).copy(); q = np.arange(len(wi)); Y[q, g4.BI[bi]] = Xs[wi, g4.BJ[bi]]; Y[q, g4.BJ[bi]] = Xs[wi, g4.BI[bi]]
vx = g4.values(Xs.astype(np.float64)); vy = g4.values(Y); rr = vy['sign'] * vx['sign'][wi] * np.exp(vy['logabs'] - vx['logabs'][wi]); rate2, d2 = g4.finish(Xs, anti, wi, bi, rr)
res['rows_vs_values_EJ4'] = dict(max_rate=float(np.max(np.abs(rate - rate2))), max_dFN=float(np.max(np.abs(d - d2))), n_rows=int(len(wi)))
print('(b)', res['b'], '\nb13', res['b13'], '\nrows', res['rows_vs_values_EJ4'], flush=True)
# (c)
TH = GB.THETA_TAIL; Xc = X[:nconf]
gP2, inf2 = GP.build_guide(TH, 'cbeecc75', WCH); gB, inf1 = GB.build_guide('B1', WCH)
ra, da = gP2.rows(Xc); lba = gP2.last_lb.copy(); rb, db = gB.rows(Xc); lbb = gB.last_lb.copy()
gBr, _ = GP.build_guide(TH, 'cbeecc75', WCH, broken='nosign'); rc, dc = gBr.rows(Xc)
res['c'] = dict(n=len(Xc), theta=TH, theta_sha_ok=inf2['theta_sha256'].startswith('cbeecc75'), max_rate=float(np.max(np.abs(ra - rb))), max_dFN=float(np.max(np.abs(da - db))), max_last_lb=float(np.max(np.abs(lba - lbb))),
                scale_rate=float(np.max(np.abs(rb))), broken_nosign_max_rate=float(np.max(np.abs(rc - rb))), lam=inf2['lam'])
print('(c)', res['c'], flush=True)
json.dump(res, open(outj, 'w'), indent=1); print('wrote', outj)
