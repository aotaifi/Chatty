"""exp1_c0_known.py (experiment 1, 12-03): known cases for gfmc_b2.P1Guide mode 'C0' (psi = sgn(S)|S| exp(net(spins))).  usage: exp1_c0_known.py OUT.json [NCONF]
Env: G8_PROD8 = the snapshot params (default rb8_prod params_01000.npz = S), G8_PROD8_SHA (its sha256), G8_CONSTS (any consts.json: P0/C0 do not use alpha, E; w sets the sign), GB_THETA (grade_bare import).
(a) net == 0 (zero last layer, as at init): C0 rows (rate, d_FN) and values (logabs, sign) == P0 to 1e-11 (REGISTERED line), on NCONF configurations of the pool (Born rows + tail rows).
(b) BROKEN: ONE last-layer weight perturbed (+0.05): C0 rows must differ from P0 (max |rate diff| > 1e-3) and from the zero net.
(c) rows ratio == values ratio for the perturbed net: psi(y)/psi(x) from values() = rows rate / H_b-less ratio (checked through rate == |H_b| psi(y)/psi(x) wherever the walker rate is the FN rate).
Also prints the S load check: sha256 of G8_PROD8 vs G8_PROD8_SHA and PL.PP2.from_rbmpp_npz shapes."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault('G8_PROD8', '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_01000.npz')
os.environ.setdefault('G8_PROD8_SHA', '0ae7ca5b1f72a69bbf7cacd91177a26adbd69f45f565359b71454c5c87f0c355')
os.environ.setdefault('G8_CONSTS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/inputs/consts.json')
import gfmc_b2 as G2, gfmc_aug8 as G8, pp2_lemma as PL, grade_hl as GH, s1_8x8_lib as S1L
import exp1_c0_net as C0M
out = sys.argv[1]; nconf = int(sys.argv[2]) if len(sys.argv) > 2 else 200
T = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets'
words = np.load(f'{T}/words.npy', mmap_mode='r'); src = np.load(f'{T}/src.npy', mmap_mode='r'); rng = np.random.default_rng(11)
idx = np.sort(np.concatenate([rng.choice(np.nonzero(src == 1)[0], nconf // 2, replace=False), rng.choice(np.nonzero(src == 0)[0], nconf - nconf // 2, replace=False)]))
X = S1L.unpack_words(np.asarray(words[idx])).astype(np.int8); Xf = X.astype(np.float64)
assert GH.sha(G8.PROD8) == G8.PROD8_SHA, 'G8_PROD8 sha mismatch'
al, E, w = G8.m1_consts(); p0 = PL.PP2.from_rbmpp_npz(G8.PROD8)
res = dict(params=G8.PROD8, params_sha256=G8.PROD8_SHA, n=int(len(X)), arch=C0M.ARCH, f_shape=list(np.asarray(p0.f1).shape) if hasattr(p0, 'f1') else None)
mk = lambda mode, **kw: G2.P1Guide(p0, al, E, w, chunk=32, mode=mode, **kw)
net0 = C0M.C0Net(); netp = net0.with_perturbed(delta=0.05)
assert float(np.abs(net0.net(Xf)).max()) == 0.0, 'zero-init net is not exactly 0'
gP0 = mk('P0'); gC0 = mk('C0', c0=net0); gCp = mk('C0', c0=netp)
def cmp(g1, g2):
    r1, d1 = g1.rows(X); r2, d2 = g2.rows(X); nz = (r1 != 0) | (r2 != 0)
    rel = np.where(nz, np.abs(r1 - r2) / np.maximum(np.abs(r2), 1e-300), 0.0)
    return dict(max_abs_rate=float(np.abs(r1 - r2).max()), max_rel_rate=float(rel.max()), max_abs_dFN=float(np.abs(d1 - d2).max()), max_rel_dFN=float(np.max(np.abs(d1 - d2) / np.abs(d2))), pattern_equal=bool(np.array_equal(r1 != 0, r2 != 0)))
def vals(g1, g2):
    a = g1.values(Xf); b = g2.values(Xf); return dict(max_dlogabs=float(np.abs(a['logabs'] - b['logabs']).max()), n_sign_diff=int((a['sign'] != b['sign']).sum()))
res['a_zero_net_vs_P0'] = dict(rows=cmp(gC0, gP0), values=vals(gC0, gP0)); print('(a)', json.dumps(res['a_zero_net_vs_P0']), flush=True)
res['b_perturbed_vs_P0'] = dict(rows=cmp(gCp, gP0), values=vals(gCp, gP0), net_max_abs=float(np.abs(netp.net(Xf)).max())); print('(b)', json.dumps(res['b_perturbed_vs_P0']), flush=True)
# (c) rows ratio vs values ratio, perturbed net: rate_b = |H_b| s? psi(y)/psi(x) for violated-free bonds -> compare ratio of C0-rate to P0-rate with exp(net(y)-net(x)) directly
rP, _ = gP0.rows(X); rC, _ = gCp.rows(X); anti = X[:, gP0.BI] != X[:, gP0.BJ]; wi, bi = np.nonzero(anti)
Y = Xf[wi].copy(); q = np.arange(len(wi)); Y[q, gP0.BI[bi]] = Xf[wi, gP0.BJ[bi]]; Y[q, gP0.BJ[bi]] = Xf[wi, gP0.BI[bi]]
fac = np.exp(netp.net(Y) - netp.net(Xf)[wi]); m = rP[wi, bi] > 0
res['c_rate_ratio_vs_netfactor'] = dict(max_abs=float(np.max(np.abs(rC[wi, bi][m] - rP[wi, bi][m] * fac[m]) / rP[wi, bi][m])), n=int(m.sum()), max_abs_fac_minus_1=float(np.abs(fac - 1).max()))
print('(c)', json.dumps(res['c_rate_ratio_vs_netfactor']), flush=True)
a = res['a_zero_net_vs_P0']; b = res['b_perturbed_vs_P0']
ok_a = a['rows']['max_abs_rate'] <= 1e-11 and a['rows']['max_rel_rate'] <= 1e-11 and a['rows']['max_abs_dFN'] <= 1e-11 and a['rows']['max_rel_dFN'] <= 1e-11 and a['values']['max_dlogabs'] <= 1e-11 and a['values']['n_sign_diff'] == 0
ok_b = b['rows']['max_abs_rate'] > 1e-3 and b['values']['max_dlogabs'] > 1e-3
ok_c = res['c_rate_ratio_vs_netfactor']['max_abs'] <= 1e-9
res['verdict'] = f'C0_KNOWN_CASE {"PASS" if ok_a and ok_b and ok_c else "FAIL"} a={ok_a} b={ok_b} c={ok_c}'
json.dump(res, open(out, 'w'), indent=1); print(res['verdict'])
