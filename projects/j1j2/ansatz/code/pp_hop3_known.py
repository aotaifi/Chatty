"""pp_hop3_known.py: known cases of pp_hop3 (three-exchange ratio kernel, two-hop guide 'Q2', moments).  Each case also runs its BROKEN version, which must FAIL.
  case1  4x4: every configuration of the S^z = 0 sector (12,870), every endpoint up to THREE exchanges (unique flip masks, BFS): kernel ratio
         (net-set minor of M(x), (-1)^k) vs direct det.  Broken: (-1)^k dropped; net-set cancellation skipped (minor over the OR of the path's bonds, on paths).
  case2  4x4 exact: (p0 + c1 (H - E) + c2 (H - E)^2) psi of the fast guide kernel at every configuration (x as walker) and at every neighbour y vs the dense
         matrix product; <H^k>, k <= 7 (depth-4 generic kernel; k <= 6 also from the fast kernel) vs psi^T H^k psi.  Broken: no (-1)^k, no net sets, a dropped path.
  case3  6x6: guide values at x and at every neighbour on >= 1000 configurations vs explicit path enumeration (y -> z -> w, no dedup) with direct determinants.
  case4  8x8: c2 = 0 reproduces mode X1 (gfmc_b2.P1Guide mode K on the same pair product, two-swap f64) rate and d_FN on 200 rows.
usage: python pp_hop3_known.py case1|case2|case3|case4 [--out json] ..."""
import argparse, json, os, sys, time, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'pp8_pure')); sys.path.insert(1, os.path.join(HERE, 'm1'))
import pp_hop3 as H3
import jax, jax.numpy as jnp

PP8 = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/pp_params_final.npz'
CONSTS8 = '/project/theorie/a/A.Otaifi/runs/j1j2/pp8_pure/stageA/inputs/pp_consts.json'


def tinv_f(L, bc=(-1, -1), seed=0, scale=0.6, pert=0.0):
    """translation-invariant singlet pairing (pp8_tinv.build) with random decaying theta; pert > 0 adds pert x a random symmetric matrix
    (breaks the lattice symmetry: no exact zeros of psi; case 2 uses it because the Born-row moment identity misses configurations with psi(x) = 0)."""
    import pp8_tinv as T
    A, disp = T.build(L, bc); rng = np.random.default_rng(seed)
    r = np.array([min(dx, L - dx) + min(dy, L - dy) for dx, dy in disp])
    th = rng.normal(size=A.shape[1]) * np.exp(-scale * r)
    f = (A @ th).reshape(L * L, L * L)
    if pert:
        R = np.random.default_rng(seed + 1000).normal(size=f.shape); f = f + pert * (R + R.T) / 2
    return f


def sector(N):
    from math import comb
    codes = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2], np.int64)
    X = (((codes[:, None] >> np.arange(N)) & 1) * 2 - 1).astype(np.float64)
    return codes, X


def dense_H(lat, codes, X):
    import scipy.sparse as sp
    idx = {c: i for i, c in enumerate(codes)}; N = lat.N
    diag = 0.25 * np.sum(lat.JB[None] * X[:, lat.BI] * X[:, lat.BJ], 1)
    rows, cols, vals = [], [], []
    for b in range(lat.NB):
        i, j = lat.BI[b], lat.BJ[b]; anti = X[:, i] != X[:, j]; src = np.nonzero(anti)[0]
        dst = [idx[c] for c in (codes[src] ^ ((1 << int(i)) | (1 << int(j))))]
        rows += list(src); cols += dst; vals += [lat.HW[b]] * len(src)
    Hm = sp.csr_matrix((vals, (rows, cols)), shape=(len(codes),) * 2) + sp.diags(diag)
    return Hm


def rel(a, b, floor):
    return float(np.max(np.abs(a - b)) / floor)


# ------------------------------------------------------------------------------------------ case 1
def case1(a):
    L = 4; lat = H3.Lat(L); f = tinv_f(L, seed=a.seed); codes, X = sector(lat.N); N = lat.N
    s, la = H3.psi_np(f, X); psi = s * np.exp(la); lut = -np.ones(1 << N, np.int64); lut[codes] = np.arange(len(codes))
    Mb = jnp.asarray(lat.MB); BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ)
    from math import comb
    caps = (1 + lat.NB, 4000, comb(16, 8))

    def endpoints(x):                                          # unique masks within 3 exchanges (BFS), by level
        T = [jnp.zeros(1, jnp.uint64)]
        for j in range(3):
            prev = T[-1]; v = prev != H3.SENT; pz = jnp.where(v, prev, jnp.uint64(0)); z = H3._spins(x, pz, N)
            ac = (z[:, BI] != z[:, BJ]) & v[:, None]
            u, nu = H3._uniq(jnp.concatenate([prev, jnp.where(ac, pz[:, None] ^ Mb[None, :], H3.SENT).ravel()]), caps[j]); T.append(u)
        return T[-1], nu

    @jax.jit
    def per(fj, x):
        M4, sg, lab = H3.build_M4(fj, x); m, nu = endpoints(x); v = m != H3.SENT; mm = jnp.where(v, m, jnp.uint64(0))
        r = H3._ratio_mask(M4, x, mm, 3); rb = H3._ratio_mask(M4, x, mm, 3, 'no_sign')
        return mm, v, r, rb, nu, sg * jnp.exp(lab)
    fj = jnp.asarray(f); xcode = (((X > 0).astype(np.int64)) << np.arange(N)).sum(1)
    worst = dict(k1=0.0, k2=0.0, k3=0.0); worst_p = dict(worst); worst_b = 0.0; npairs = 0; nmax = 0; psi_dev = 0.0; t0 = time.time()
    good = np.abs(psi) > 1e-12 * np.abs(psi).max(); nzero = int((~good).sum())   # psi(x) = 0: no walker there, M(x) undefined
    for i in np.nonzero(good)[0]:
        mm, v, r, rb, nu, px = per(fj, jnp.asarray(X[i]))
        mm = np.asarray(mm); v = np.asarray(v); r = np.asarray(r); rb = np.asarray(rb); nmax = max(nmax, int(nu))
        psi_dev = max(psi_dev, abs(float(px) - psi[i]) / abs(psi[i]))
        y = lut[xcode[i] ^ mm[v].astype(np.int64)]; assert np.all(y >= 0)
        truth = psi[y] / psi[i]; k = np.array([bin(int(q)).count('1') // 2 for q in mm[v]])
        scale = np.max(np.abs(truth))
        devs = np.abs(r[v] - truth) / scale                                        # PRIMARY: relative to the row's largest ratio
        devp = np.abs(r[v] - truth) / np.maximum(np.abs(truth), 1e-3 * scale)       # per endpoint, floored at 1e-3 of the row's largest ratio
        for kk in (1, 2, 3):
            if np.any(k == kk):
                worst[f'k{kk}'] = max(worst[f'k{kk}'], float(devs[k == kk].max())); worst_p[f'k{kk}'] = max(worst_p[f'k{kk}'], float(devp[k == kk].max()))
        worst_b = max(worst_b, float((np.abs(rb[v] - truth) / scale).max()))
        npairs += int(v.sum())
        if i % 2000 == 0: print(f'case1 {i}/{len(X)} worst {worst} {worst_p} broken_nosign {worst_b:.3g} {time.time() - t0:.0f}s', flush=True)
    # broken 2: net-set cancellation skipped, on explicit 3-exchange paths with an undone or shared exchange (sample of rows)
    rng = np.random.default_rng(1); wb = 0.0; nb = 0
    for i in rng.choice(np.nonzero(good)[0], 200, replace=False):
        x = X[i]; M4 = H3.M4_np(f, x)
        for _ in range(200):
            s_ = x.copy(); seq = []
            for _k in range(3):
                ab = np.nonzero(s_[lat.BI] != s_[lat.BJ])[0]; b = ab[rng.integers(len(ab))]; seq.append(b)
                s_[[lat.BI[b], lat.BJ[b]]] = s_[[lat.BJ[b], lat.BI[b]]]
            sites = [q for b in seq for q in (lat.BI[b], lat.BJ[b])]
            if len(set(sites)) == 6: continue
            A = [q for q in set(sites) if x[q] > 0]; B = [q for q in set(sites) if x[q] < 0]
            if len(A) != len(B): continue
            truth = psi[lut[int(((s_ > 0).astype(np.int64) << np.arange(N)).sum())]] / psi[i]
            got = H3.ratio_np(M4, A, B)
            wb = max(wb, abs(got - truth) / max(abs(truth), 1e-3 * np.abs(psi).max() / abs(psi[i]))); nb += 1
    tol = 1e-10; ok = max(worst.values()) <= tol and psi_dev <= 1e-10
    res = dict(case='case1 4x4 brute force', configs=len(X), configs_psi_zero_skipped=nzero, endpoints_checked=npairs, max_unique_endpoints_per_row=nmax, max_dev_rel_rowmax=worst, max_dev_rel_endpoint_floor_1em3=worst_p, psi_build_vs_direct=psi_dev,
               broken_no_sign=worst_b, broken_no_net_paths=nb, broken_no_net=wb, tol=tol,
               verdict='PASS' if ok and worst_b > 1e-3 and wb > 1e-3 else 'FAIL')
    return res


# ------------------------------------------------------------------------------------------ case 2
def ball_caps(lat, codes, X, D):
    """exact static caps of the BFS tables T_1..T_{D-1}: largest ball of j exchanges (j < D) over the sector (sparse adjacency powers)."""
    A = (dense_H(lat, codes, X) != 0).astype(np.int8).tocsr(); A.data[:] = 1; B = A.copy(); caps = []
    for j in range(1, D):
        caps.append(int(np.diff(B.indptr).max())); B = B @ A; B.data[:] = 1
    return tuple(caps)


def case2part(a):
    """kernel outputs of case 2 on rows [start, start + n) of the 4x4 sector -> npz (a.out): fast kernel (ok / no_sign / no_net), depth-4 generic (ok; no_sign on the first nbroken rows)."""
    L = 4; lat = H3.Lat(L); f = tinv_f(L, seed=a.seed, pert=a.pert); codes, X = sector(lat.N); sl_ = slice(a.start, min(a.start + a.n, len(X))); Xp = X[sl_]
    caps = ball_caps(lat, codes, X, 4); out = dict(start=a.start, stop=sl_.stop, caps=np.array(caps)); t0 = time.time()
    for br in (None, 'no_sign', 'no_net'):
        h = H3.hop3(f, Xp, dA=H3.dmax_of(lat, X), broken=br, wchunk=64)                 # one padded bond count for every part
        for k in ('sgn', 'lab', 'Aidx', 'Am', 'r1', 'P1x', 'P2x', 'P3x', 'P1y', 'P2y', 'misses', 'n1', 'n2', 'rerr'): out[f'{br}_{k}'] = h[k]
        print(f'case2part {a.start} hop3 {br} {time.time() - t0:.0f}s', flush=True)
    g = H3.hopD(f, Xp, 4, caps=caps, wchunk=16)
    for k in ('sgn', 'lab', 'Px', 'Py', 'sizes', 'misses'): out[f'D_{k}'] = g[k]
    gb = H3.hopD(f, Xp[:a.nbroken], 4, caps=caps, wchunk=16, broken='no_sign'); out['Db_Px'] = gb['Px']; out['Db_sgn'] = gb['sgn']; out['Db_lab'] = gb['lab']
    print(f'case2part {a.start} hopD {time.time() - t0:.0f}s', flush=True)
    np.savez(a.out, **out); return dict(case='case2part', start=a.start, stop=sl_.stop, sec=time.time() - t0, verdict='DONE')


def case2(a):
    L = 4; lat = H3.Lat(L); f = tinv_f(L, seed=a.seed, pert=a.pert); codes, X = sector(lat.N); N = lat.N
    s, la = H3.psi_np(f, X); psi = s * np.exp(la); Hm = dense_H(lat, codes, X)
    lut = -np.ones(1 << N, np.int64); lut[codes] = np.arange(len(codes)); xcode = (((X > 0).astype(np.int64)) << np.arange(N)).sum(1)
    E = float(psi @ (Hm @ psi) / (psi @ psi)); p0, c1, c2 = 1.0, -0.31, 0.047
    v1 = Hm @ psi - E * psi; v2 = Hm @ v1 - E * v1; tgt = p0 * psi + c1 * v1 + c2 * v2            # dense (p0 + c1 (H-E) + c2 (H-E)^2) psi
    good = np.abs(psi) > 1e-12 * np.abs(psi).max(); out = {}
    import glob
    parts = sorted(glob.glob(os.path.join(a.parts, 'part_*.npz')), key=lambda q: int(np.load(q)['start']))
    P = [dict(np.load(q, allow_pickle=False)) for q in parts]; assert sum(int(q['stop']) - int(q['start']) for q in P) == len(X) and int(P[0]['start']) == 0, 'parts do not cover the sector'
    cat = lambda k: np.concatenate([q[k] for q in P])
    for br in (None, 'no_sign', 'no_net'):
        t0 = time.time(); h = {k: cat(f'{br}_{k}') for k in ('sgn', 'lab', 'Aidx', 'Am', 'r1', 'P1x', 'P2x', 'P3x', 'P1y', 'P2y', 'misses', 'n1', 'n2', 'rerr')}
        px = h['sgn'] * np.exp(h['lab'])
        Qx = H3.guide_q(1.0, h['P1x'], h['P2x'], p0, c1, c2, E) * px
        dx = np.where(good, np.abs(Qx - tgt), 0.0) / np.abs(tgt).max()
        # neighbours: y_a = x ^ bond Aidx
        Ay = h['Aidx']; ycode = xcode[:, None] ^ ((1 << lat.BI[Ay].astype(np.int64)) | (1 << lat.BJ[Ay].astype(np.int64)))
        yi = lut[ycode]; Qy = H3.guide_q(h['r1'], h['P1y'], h['P2y'], p0, c1, c2, E) * px[:, None]
        dy = np.where(h['Am'] & good[:, None], np.abs(Qy - tgt[np.where(yi >= 0, yi, 0)]), 0.0) / np.abs(tgt).max()
        mom3 = H3.moments(np.stack([np.ones(good.sum()), h['P1x'][good], h['P2x'][good], h['P3x'][good]], 1), weights=psi[good] ** 2)
        out[str(br)] = dict(max_dev_x=float(dx.max()), max_dev_y=float(dy.max()), misses=int(h['misses'][good].max()), psi_zero_rows=int((~good).sum()), n1max=int(h['n1'][good].max()), n2max=int(h['n2'][good].max()),
                            rerr=float(h['rerr'][good].max()), sec=time.time() - t0, mom_fast=mom3)
        print('case2', br, out[str(br)], flush=True)
    # moments: exact psi^T H^k psi / psi^T psi, k <= 8
    ex = {}; v = psi.copy(); nrm = psi @ psi; vs = [psi]
    for k in range(1, 9): vs.append(Hm @ vs[-1])
    for k in range(9): ex[k] = float(psi @ vs[k] / nrm)
    g = {k: cat(f'D_{k}') for k in ('sgn', 'lab', 'Px', 'Py', 'sizes', 'misses')}; assert int(g['misses'][good].max()) == 0
    momD = H3.moments(g['Px'][good], weights=psi[good] ** 2)
    momdev = {k: abs(momD[k] - ex[k]) / max(1.0, abs(ex[k])) for k in momD}
    momdev_fast = {k: abs(out['None']['mom_fast'][k] - ex[k]) / max(1.0, abs(ex[k])) for k in out['None']['mom_fast']}
    # broken depth-4 kernel ((-1)^k dropped): per-row P_m(x) vs dense on the rows it ran on
    Pb = np.concatenate([q['Db_Px'] for q in P]); ib = np.concatenate([np.arange(int(q['start']), int(q['start']) + len(q['Db_Px'])) for q in P])
    pxb = np.concatenate([q['Db_sgn'] * np.exp(q['Db_lab']) for q in P]); gb_ = good[ib]
    momB_dev = max(float(np.abs(Pb[gb_, m] * pxb[gb_] - vs[m][ib][gb_]).max() / np.abs(vs[m]).max()) for m in range(1, 5))
    Pg = g['Px']; pxg = g['sgn'] * np.exp(g['lab'])
    Px_dev = max(float(np.abs(Pg[good, m] * pxg[good] - vs[m][good]).max() / np.abs(vs[m]).max()) for m in range(1, 5))
    # also the generic kernel's P at y vs dense (depth 4: P_m(y), m <= 3)
    Py = g['Py']                                                                                    # (K, 4, NB)
    vsn = [psi, Hm @ psi, Hm @ (Hm @ psi), Hm @ (Hm @ (Hm @ psi))]
    anti = X[:, lat.BI] != X[:, lat.BJ]; yc = xcode[:, None] ^ ((1 << lat.BI.astype(np.int64)) | (1 << lat.BJ.astype(np.int64)))[None, :]
    yi = lut[yc]; px = g['sgn'] * np.exp(g['lab']); gdev = 0.0
    for m in range(4):
        t = np.where(anti, vsn[m][np.where(yi >= 0, yi, 0)], 0.0); gdev = max(gdev, float(np.abs(Py[good, m] * px[good, None] - t[good]).max() / np.abs(vsn[m]).max()))
    # p = 2 Lanczos and the loop's round-2 step from the kernel's moments (k <= 5) vs dense Krylov algebra
    import scipy.linalg as sl
    Kv = np.stack([vs[0], vs[1], vs[2]], 1); Ed2 = float(sl.eigh(Kv.T @ (Hm @ Kv), Kv.T @ Kv, eigvals_only=True)[0])
    El2, cl2 = H3.lanczos_p2(momD); a1 = -0.27; E1 = ex[1] / ex[0]
    v1d = psi + a1 * (vs[1] - E1 * psi); E1d = float(v1d @ (Hm @ v1d) / (v1d @ v1d)); r2 = H3.optimal_round2(momD, a1, E1)
    v2d = v1d + r2['a2'] * (Hm @ v1d - r2['E1var'] * v1d); E2d = float(v2d @ (Hm @ v2d) / (v2d @ v2d))
    lanc = dict(E_p2_dense=Ed2, E_p2_moments=El2, coeffs_p2=cl2.tolist(), E_round1_dense=E1d, E_round1_moments=r2['E1var'], a2_opt=r2['a2'], E_round2_dense_at_a2=E2d, E_round2_moments=r2['E2var'],
                loop_step_energy=H3.loop_step_energy(momD, a1, E1, r2['a2'], r2['E1var']))
    lan_dev = max(abs(Ed2 - El2), abs(E1d - r2['E1var']), abs(E2d - r2['E2var']), abs(E2d - lanc['loop_step_energy'])) / abs(Ed2)
    tol = 1e-10
    ok = Px_dev <= tol and lan_dev <= tol and out['None']['max_dev_x'] <= tol and out['None']['max_dev_y'] <= tol and max(momdev.values()) <= tol and max(momdev_fast.values()) <= tol and gdev <= tol
    broken_fail = all(max(out[b]['max_dev_x'], out[b]['max_dev_y']) > 1e-3 for b in ('no_sign', 'no_net'))
    return dict(case='case2 4x4 exact', pert=a.pert, E=E, p0=p0, c1=c1, c2=c2, guide=out, moments_exact=ex, moments_depth4=momD, moments_dev_depth4=momdev, moments_dev_fast=momdev_fast,
                generic_Py_dev=gdev, generic_Px_dev=Px_dev, broken_generic_no_sign_Px_dev=momB_dev, parts=len(P), lanczos=lanc, lanczos_dev=lan_dev, generic_caps_sizes_max=g['sizes'].max(0).tolist(), tol=tol,
                verdict='PASS' if ok and broken_fail and momB_dev > 1e-3 else 'FAIL')


# ------------------------------------------------------------------------------------------ case 3
def case3(a):
    L = 6; lat = H3.Lat(L); N = lat.N
    f = tinv_f(L, seed=a.seed) if not a.f6 else np.load(a.f6)['f']
    rng = np.random.default_rng(a.seed)
    if a.rows6 and os.path.exists(a.rows6):
        X = np.load(a.rows6).astype(np.float64)[a.start:a.start + a.n]
    else:                                                     # Metropolis rows of |psi|^2 (exchange moves), thinned
        x = np.array([1.0, -1.0] * (N // 2)); rng.shuffle(x); s, la = H3.psi_np(f, x[None]); lp = 2 * la[0]; X = []
        it = 0
        while len(X) < a.n:                                    # one sweep = N proposals on random bonds; burn 200 sweeps, keep one row every 4 sweeps
            it += 1; b = rng.integers(lat.NB); i, j = lat.BI[b], lat.BJ[b]
            if x[i] != x[j]:
                y = x.copy(); y[i], y[j] = y[j], y[i]; s2, l2 = H3.psi_np(f, y[None])
                if np.log(rng.random()) < 2 * l2[0] - lp: x, lp = y, 2 * l2[0]
            if it >= 200 * N and it % (4 * N) == 0: X.append(x.copy())
        X = np.array(X[:a.n])
        if a.rows6: np.save(a.rows6, X.astype(np.int8)); print(f'case3: saved {len(X)} Metropolis rows of |psi|^2 to {a.rows6}'); sys.exit(0)
    p0, c1, c2, E = 1.0, -0.27, 0.035, -0.5 * N
    t0 = time.time(); h = H3.hop3(f, X, wchunk=16); tk = time.time() - t0; assert int(h['misses'].max()) == 0
    hb = H3.hop3(f, X[:a.nbroken], wchunk=16, broken='no_net')
    # direct: explicit paths x -> y -> z -> w over antiparallel bonds (every path its own term, no endpoint dedup), psi at every endpoint by a direct determinant
    t0 = time.time(); dev = 0.0; devb = 0.0
    BI, BJ, HW, JB = lat.BI, lat.BJ, lat.HW, lat.JB; MBi = ((1 << BI.astype(np.int64)) | (1 << BJ.astype(np.int64)))
    tospin = lambda c: (((c[..., None] >> np.arange(N)) & 1) * 2 - 1).astype(np.float64)
    for r, x in enumerate(X[:a.ndirect]):
        sx, lx = H3.psi_np(f, x[None]); cx = np.int64(((x > 0).astype(np.int64) << np.arange(N)).sum())

        def step(codes):                                   # codes (...,) -> next codes (..., NB), mask of antiparallel bonds, diag of codes
            sp = tospin(codes); ac = sp[..., BI] != sp[..., BJ]
            return codes[..., None] ^ MBi, ac, 0.25 * np.sum(JB * sp[..., BI] * sp[..., BJ], -1)
        y, ay, dx_ = step(np.array(cx)); z, az, dy_ = step(y); w, aw, dz_ = step(z)   # y (NB,), z (NB, NB), w (NB, NB, NB)
        sel = ay[:, None, None] & az[:, :, None] & aw
        allc = np.unique(np.concatenate([[cx], y[ay], z[ay[:, None] & az], w[sel]]))
        sk, lk = H3.psi_np(f, tospin(allc)); val = sk * np.exp(lk - lx[0])                    # psi / |psi(x)|
        P0 = lambda c: val[np.searchsorted(allc, c)]
        P1z = dz_ * np.where(ay[:, None] & az, P0(np.where(ay[:, None] & az, z, cx)), 0.0) + np.sum(np.where(sel, HW * P0(np.where(sel, w, cx)), 0.0), -1)    # (NB, NB) per path (a, b)
        P1y = dy_ * np.where(ay, P0(np.where(ay, y, cx)), 0.0) + np.sum(np.where(ay[:, None] & az, HW * P0(np.where(ay[:, None] & az, z, cx)), 0.0), -1)
        P2y = dy_ * P1y + np.sum(np.where(ay[:, None] & az, HW * P1z, 0.0), -1)
        P1x = dx_ * 1.0 * sx[0] + np.sum(np.where(ay, HW * P0(np.where(ay, y, cx)), 0.0))
        P2x = dx_ * P1x + np.sum(np.where(ay, HW * P1y, 0.0))
        qx = H3.guide_q(sx[0], P1x, P2x, p0, c1, c2, E); qy = H3.guide_q(P0(np.where(ay, y, cx)), P1y, P2y, p0, c1, c2, E)[ay]
        kx = H3.guide_q(1.0, h['P1x'][r], h['P2x'][r], p0, c1, c2, E) * sx[0]                         # kernel, in units of |psi(x)|
        ky = (H3.guide_q(h['r1'][r], h['P1y'][r], h['P2y'][r], p0, c1, c2, E) * sx[0])[h['Am'][r]]
        assert np.array_equal(h['Aidx'][r][h['Am'][r]], np.nonzero(ay)[0])
        sc = max(abs(qx), np.abs(qy).max()); dev = max(dev, abs(kx - qx) / sc, float(np.abs(ky - qy).max() / sc))
        if r < a.nbroken:
            kyb = (H3.guide_q(hb['r1'][r], hb['P1y'][r], hb['P2y'][r], p0, c1, c2, E) * sx[0])[hb['Am'][r]]; devb = max(devb, float(np.abs(kyb - qy).max() / sc))
        if r % 100 == 0: print(f'case3 row {r} dev {dev:.3g} broken {devb:.3g} endpoints {len(allc)} paths {int(sel.sum())} {time.time() - t0:.0f}s', flush=True)
    tol = 1e-10
    return dict(case='case3 6x6 sampled', rows=int(a.ndirect), start=a.start, rows_file=a.rows6, seed=a.seed, kernel_rows=len(X), kernel_sec=tk, max_rel_dev=dev, broken_no_net_rows=int(a.nbroken), broken_no_net=devb,
                n1max=int(h['n1'].max()), n2max=int(h['n2'].max()), tol=tol, verdict='PASS' if dev <= tol and devb > 1e-3 else 'FAIL')


# ------------------------------------------------------------------------------------------ case 4

def direct_q_2hop(f, lat, x, p0, c1, E):
    """c2 = 0 guide values Q(v)/|psi(x)| at x and at every antiparallel neighbour y (bond order) from direct determinants of every endpoint within two exchanges."""
    N = lat.N; BI, BJ, HW, JB = lat.BI, lat.BJ, lat.HW, lat.JB; MBi = ((1 << BI.astype(np.int64)) | (1 << BJ.astype(np.int64)))
    tospin = lambda c: (((c[..., None] >> np.arange(N)) & 1) * 2 - 1).astype(np.float64)
    sx, lx = H3.psi_np(f, x[None]); cx = np.int64(((x > 0).astype(np.int64) << np.arange(N)).sum())
    def step(codes):
        sp = tospin(codes); ac = sp[..., BI] != sp[..., BJ]; return codes[..., None] ^ MBi, ac, 0.25 * np.sum(JB * sp[..., BI] * sp[..., BJ], -1)
    y, ay, dx_ = step(np.array(cx)); z, az, dy_ = step(y); m2 = ay[:, None] & az
    allc = np.unique(np.concatenate([[cx], y[ay], z[m2]])); sk, lk = H3.psi_np(f, tospin(allc)); val = sk * np.exp(lk - lx[0])
    P0 = lambda c: val[np.searchsorted(allc, c)]
    P0y = np.where(ay, P0(np.where(ay, y, cx)), 0.0)
    P1y = dy_ * P0y + np.sum(np.where(m2, HW * P0(np.where(m2, z, cx)), 0.0), -1)
    P1x = dx_ * sx[0] + np.sum(np.where(ay, HW * P0y, 0.0))
    return H3.guide_q(sx[0], P1x, 0.0, p0, c1, 0.0, E), H3.guide_q(P0y, P1y, 0.0, p0, c1, 0.0, E), ay

def case4(a):
    os.environ.setdefault('GFMC_M1_CODE', os.path.join(HERE, 'm1'))
    import gfmc_b2 as G2, pp2_lemma as PL, s3_lib as S3
    from pp_hop3_grade import PPHop3Guide
    rows = np.load(a.rows8)[:a.n].astype(np.int8) if a.rows8.endswith('.npy') else None
    if rows.ndim == 3: rows = rows.reshape(-1, 64)[:a.n]
    base = S3.Base(PP8, CONSTS8); f, L = H3.load_pp(PP8)
    gK = G2.P1Guide(base.p, base.alpha, base.E, base.w, dtype='f64', mode='K', precision='f64', ratios='twoswap', eval_path='dedup', audit=2, audit_tol=1e-11, chunk=256)
    rK, dK = gK.rows(rows)
    out = {}
    for name, c1, br in (('ok', base.alpha, None), ('broken_alpha', base.alpha * 1.01, None), ('broken_no_sign', base.alpha, 'no_sign')):
        g = PPHop3Guide(f, p0=1.0, c1=c1, c2=0.0, E=base.E, w=base.w, broken=br)
        r, d = g.rows(rows)
        sc = np.maximum(np.abs(dK), 1.0)
        out[name] = dict(rate_max_rowmax=float((np.abs(r - rK).max(1) / np.maximum(np.abs(rK).max(1), 1e-300)).max()), rate_max_abs=float(np.abs(r - rK).max()), rate_max_rel=float((np.abs(r - rK) / np.maximum(np.abs(rK), 1e-300)).max(where=rK != 0, initial=0.0)),
                         dFN_max_rel=float((np.abs(d - dK) / sc).max()), misses=g.misses)
        print('case4', name, out[name], flush=True)
    g0 = PPHop3Guide(f, p0=1.0, c1=0.0, c2=0.0, E=base.E, w=base.w); gP = G2.P1Guide(base.p, base.alpha, base.E, base.w, dtype='f64', mode='P0', precision='f64', chunk=256)
    r0, d0 = g0.rows(rows); rP, dP = gP.rows(rows)
    out['p0_vs_P0'] = dict(rate_max_rowmax=float((np.abs(r0 - rP).max(1) / np.maximum(np.abs(rP).max(1), 1e-300)).max()), rate_max_rel=float((np.abs(r0 - rP) / np.maximum(np.abs(rP), 1e-300)).max(where=rP != 0, initial=0.0)), dFN_max_rel=float((np.abs(d0 - dP) / np.maximum(np.abs(dP), 1)).max()))
    # direct determinant reference on the rows where the two codes differ most: which one is off?
    lat = H3.Lat(8); g1 = PPHop3Guide(f, p0=1.0, c1=base.alpha, c2=0.0, E=base.E, w=base.w); r1_, d1_ = g1.rows(rows)
    rowsc = np.maximum(np.abs(rK).max(1), 1e-300); dd = np.abs(r1_ - rK).max(1) / rowsc; worst = np.argsort(-dd)[:a.nworst]
    dev_new = 0.0; dev_K = 0.0
    for i in worst:
        qx, qy, ay = direct_q_2hop(f, lat, rows[i].astype(np.float64), 1.0, base.alpha, base.E)
        rat = np.real(base.w * qy) / np.real(base.w * qx); anti = ay
        rr = np.zeros(lat.NB); K_ = 0.5 * lat.JB; rr = np.where(anti & (rat < 0), -K_ * rat, 0.0)      # rate as GuideBase.finish
        dev_new = max(dev_new, float(np.abs(r1_[i] - rr).max() / rowsc[i])); dev_K = max(dev_K, float(np.abs(rK[i] - rr).max() / rowsc[i]))
    out['direct_on_worst_rows'] = dict(rows=len(worst), new_vs_direct_rowmax=dev_new, X1_vs_direct_rowmax=dev_K, new_vs_X1_rowmax=float(dd.max()))
    print('case4 direct', out['direct_on_worst_rows'], flush=True)
    # criterion: rates relative to the row's largest rate and d_FN (relative, floor 1) within 1e-12 of X1 (per-entry relative deviations of tiny rates are reported, not gated)
    # PASS: within 1e-12 of X1, or (when X1 itself is further than 1e-12 from the direct determinants on the worst rows) within X1's own distance from them
    #       while the new mode is within 1e-12 of the direct determinants.  Recorded which branch applied.
    tol = 1e-12; dr = out['direct_on_worst_rows']; tol_x1 = max(tol, dr['X1_vs_direct_rowmax'])
    out['criterion'] = 'tol 1e-12 vs X1' if tol_x1 == tol else f'X1 is {dr["X1_vs_direct_rowmax"]:.2e} from direct dets: tol vs X1 = that, new vs direct <= 1e-12'
    ok = out['ok']['rate_max_rowmax'] <= tol_x1 and out['ok']['dFN_max_rel'] <= tol_x1 and dr['new_vs_direct_rowmax'] <= tol and out['p0_vs_P0']['rate_max_rowmax'] <= tol
    bf = all(out[b]['rate_max_rowmax'] > 1e-6 or out[b]['dFN_max_rel'] > 1e-6 for b in ('broken_alpha', 'broken_no_sign'))
    return dict(case='case4 8x8 c2 = 0 vs X1', rows=int(len(rows)), rows_file=a.rows8, res=out, tol=tol, verdict='PASS' if ok and bf else 'FAIL')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('case', choices=['case1', 'case2part', 'case2', 'case3', 'case4']); ap.add_argument('--parts', default=None); ap.add_argument('--pert', type=float, default=0.0); ap.add_argument('--out', default=None); ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--n', type=int, default=1000); ap.add_argument('--ndirect', type=int, default=1000); ap.add_argument('--nbroken', type=int, default=50)
    ap.add_argument('--rows6', default=None); ap.add_argument('--start', type=int, default=0); ap.add_argument('--f6', default=None); ap.add_argument('--rows8', default=None); ap.add_argument('--nworst', type=int, default=10)
    a = ap.parse_args(argv); t0 = time.time(); res = globals()[a.case](a); res['sec'] = time.time() - t0; res['host'] = os.uname().nodename; res['jax'] = jax.__version__
    print(json.dumps(res, indent=1, default=float)); print(f'KNOWN {a.case} {res["verdict"]}')
    if a.out: json.dump(res, open(a.out + '.json' if a.case == 'case2part' else a.out, 'w'), indent=1, default=float)   # case2part: a.out is its npz


if __name__ == '__main__':
    main()
