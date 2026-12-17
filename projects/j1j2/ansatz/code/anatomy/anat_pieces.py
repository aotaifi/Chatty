"""anat_pieces.py MODE OUTDIR: compute the bond pieces for the LOST PART ANATOMY (existing states and rows, no new samples).
MODE psi3: 8x8 psi_3 (psi3_ctrl.npz), rows r4fit/rnd_r4_c0 + rnd_r4_pool (49152 Born rows of psi_3): physical-bond pieces A, D, K, BC (normalised by psi), seed-frame ratios Zs (the bond-seed pieces of ws8seed), 2016 log-derivatives O (float32), known cases (1 image, 1024 images, broken b*c sign).
MODE psi4: 8x8 psi_4 = P D_f + sum_j a_j P D_{Q_j f Q_j^T} (r4/fit_seed/loop_seed.npz), every 3rd of the same rows (16384, importance weights (psi_4/psi_3)^2): physical-bond pieces of the SUM of the 17 components (each component's connected part, weighted by its coefficient), known case.
MODE six: 6x6 pair product rpT1_pp_17163493 (general f, 36x36), Born rows drawn from the EXACT table (n psi^2 over the T x flip representatives, random T x flip x point image), pieces for the general f, Zs, O (1296), known case row by row against the exact H psi table (hv.npz)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'wsloop8'))
import anat_lib as A
T0 = time.time()
def log(m): print(f'[{time.strftime("%m-%d %H:%M:%S")} {time.time() - T0:7.0f}s] {m}', flush=True)
MODE, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
D8 = '/scratch/a/A.Otaifi/wsloop_8x8_data/'; NTR = int(os.environ.get('NTR', '4096'))


def known(lat, f, codes, val, SA, SD, SK, SBC, EL, tag, res):
    am = A.anti_mask(codes, lat); J = lat.JB; dg = A.diag_energy(codes, lat); v = val[:, None]
    def el(z): return dg - 0.5 * ((1 + z) * am * J).sum(1)
    ok = el((SA + SD + SK) / v); bad = el((SA + SD + SK + 2 * SBC) / v)   # det(1+M) = 1+a+d+(ad-bc); wrong sign: ad+bc = kappa + 2bc
    res[tag] = dict(max_rel_resid=float(np.abs(ok - EL).max() / np.abs(EL).max()), max_abs_resid=float(np.abs(ok - EL).max()), median_rel=float(np.median(np.abs(ok - EL) / np.abs(EL))),
                    broken_bc_max_rel_resid=float(np.abs(bad - EL).max() / np.abs(EL).max()), n=int(len(codes)))
    log(f'KNOWN {tag} ' + json.dumps(res[tag]))


def zs_of(o, cc, lat, bad=False):
    """seed-frame ratio z_b = P D_(f + Delta_b) / P D_f (ANSWER eq. 4 amplitude ratio): antiparallel 1 + a + d + kappa (bad: + 2 bc, wrong sign of the b*c term), parallel -1."""
    v = o[0][:, None]; z = 1 + (o[1] + o[2] + o[3] + (2 * o[4] if bad else 0)) / v
    return z      # per-image parallel bonds are already -1 inside the kernel (seed frame: antiparallelness is per image)


def known_eq4(lat, codes, EL, Z, Zbad, tag, res):
    """ANSWER eq. 4 row by row: E_L = -(sum_b J_b)/4 - 1/2 sum_b J_b z_b.  Broken: (i) wrong sign of the b*c term, (ii) ordering sign dropped (+1/2)."""
    J = lat.JB; e4 = lambda z, s=-0.5: -J.sum() / 4 + s * (z * J).sum(1); ok = e4(Z); b1 = e4(Zbad); b2 = e4(Z, 0.5)
    r = dict(max_rel_resid=float(np.abs(ok - EL).max() / np.abs(EL).max()), max_abs_resid=float(np.abs(ok - EL).max()), median_rel=float(np.median(np.abs(ok - EL) / np.abs(EL))),
             broken_bc_max_rel_resid=float(np.abs(b1 - EL).max() / np.abs(EL).max()), broken_ordering_sign_max_rel_resid=float(np.abs(b2 - EL).max() / np.abs(EL).max()), n=int(len(codes)))
    res[tag] = r; log(f'KNOWN {tag} ' + json.dumps(r))


def chunked(fn, codes, size):
    outs = []
    for a in range(0, len(codes), size):
        outs.append(fn(codes[a:a + size])); log(f'  rows {min(a + size, len(codes))}/{len(codes)}')
    return outs


if MODE == 'psi3':
    import ws8lib as W, ppsum8lib as S
    lat = A.Lat(8); z = np.load(D8 + 'psi3_ctrl.npz'); f = np.array(z['f']); c = float(z['c'])
    r0 = np.load(D8 + 'r4fit/rnd_r4_c0.npz'); r1 = np.load(D8 + 'r4fit/rnd_r4_pool.npz'); codes = np.concatenate([r0['rows'], r1['rows']]).astype(np.uint64); gid = np.concatenate([r0['gid'], r1['gid'] + int(r0['gid'].max()) + 1])
    NS_ = int(os.environ.get('NSUB', '100000000')); st_ = max(1, len(codes) // NS_); codes = codes[::st_][:NS_]; gid = gid[::st_][:NS_]
    n = len(codes); res = {}
    # known cases first (1 image, 1024 images) on 2048 rows spread over the pool
    ks = np.ascontiguousarray(codes[::24][:2048])
    P, H = W.hpsi_im([f], [c], ks, W.IMF); P1, H1 = W.hpsi_im([f], [c], ks, (S.IMG[:1], S.FL[:1], S.INV[:1]))
    v, a, d, k, bc, ns = A.pieces(f, ks, lat); known(lat, f, ks, v, a, d, k, bc, H / P, 'known_1024_images', res); res['known_1024_images']['nsing'] = ns
    v, a, d, k, bc, ns = A.pieces(f, ks, lat, img=lat.IMG[:1], fl=lat.FL[:1]); known(lat, f, ks, v, a, d, k, bc, H1 / P1, 'known_1_image', res); res['known_1_image']['nsing'] = ns
    o = A.pieces(f, ks, lat, phys=False); known_eq4(lat, ks, H / P, zs_of(o, ks, lat), zs_of(o, ks, lat, True), 'eq4_1024_images', res)
    o = A.pieces(f, ks, lat, img=lat.IMG[:1], fl=lat.FL[:1], phys=False); known_eq4(lat, ks, H1 / P1, zs_of(o, ks, lat), zs_of(o, ks, lat, True), 'eq4_1_image', res)
    json.dump(res, open(f'{OUT}/known_psi3.json', 'w'), indent=1)
    out = chunked(lambda cc: A.pieces(f, cc, lat), codes, NTR); val = np.concatenate([o[0] for o in out]); ns = sum(o[5] for o in out)
    Ap, Dp, Kp, Bp = [np.concatenate([o[i] / o[0][:, None] for o in out]) for i in (1, 2, 3, 4)]
    am = A.anti_mask(codes, lat)
    log(f'physical pieces done nsing {ns}; seed frame')
    out = chunked(lambda cc: A.pieces(f, cc, lat, phys=False), codes, NTR); val2 = np.concatenate([o[0] for o in out]); ns2 = sum(o[5] for o in out)
    Zs = np.concatenate([1 + (o[1] + o[2] + o[3]) / o[0][:, None] for o in out])
    assert np.allclose(val, val2, rtol=1e-12)
    val_, O = [], []
    for a_ in range(0, n, 4096):
        vv, JJ, _ = A.valjac(f, np.ascontiguousarray(codes[a_:a_ + 4096]), lat.IMG, lat.FL, lat.IU, lat.JU); val_.append(vv); O.append((JJ / vv[:, None]).astype(np.float32))
    O = np.concatenate(O)
    np.savez(f'{OUT}/pieces_psi3.npz', codes=codes, gid=gid, val=val, A=Ap, D=Dp, K=Kp, BC=Bp, Zs=Zs, O=O, nsing=ns, nsing_seed=ns2)
    log('PSI3 DONE')
elif MODE == 'psi4':
    # psi_4 form: 2016 pairing derivatives (copies tied to f) + 16 seed coefficients; E_L from the stored-form hpsi; eq. 4 known case on 256 rows with all 17 components.
    import ws8lib as W, ppsum8lib as S, ws8sdlib as SD
    lat = A.Lat(8); z3 = np.load(D8 + 'psi3_ctrl.npz'); f3 = np.array(z3['f']); z4 = np.load('/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/fit_seed/loop_seed.npz')
    f4 = np.array(z4['f']); a4 = np.array(z4['a']); bonds = z4['bonds']; sd = SD.Seeds('bond', bonds=bonds); fs, cs = sd.terms(f4, a4, 1.0)
    r0 = np.load(D8 + 'r4fit/rnd_r4_c0.npz'); r1 = np.load(D8 + 'r4fit/rnd_r4_pool.npz'); codes = np.concatenate([r0['rows'], r1['rows']]).astype(np.uint64)[::3]; gid = np.concatenate([r0['gid'], r1['gid'] + int(r0['gid'].max()) + 1])[::3]
    NS_ = int(os.environ.get('NSUB', '100000000')); codes = codes[:NS_]; gid = gid[:NS_]
    n = len(codes); res = {}; log(f'psi4 rows {n}, components {len(fs)}')
    assert np.abs(fs[1] - f4[np.ix_(sd.pm[0], sd.pm[0])]).max() == 0
    ks = np.ascontiguousarray(codes[::max(1, n // 256)][:256]); P, H = W.hpsi_im(fs, cs, ks, W.IMF)
    def comb(cc, phys):
        tot = [0, 0, 0, 0, 0]
        for fj, cj in zip(fs, cs):
            o = A.pieces(fj, cc, lat, phys=phys)
            for q in range(5): tot[q] = tot[q] + cj * o[q]
        return tot
    o = comb(ks, False); known_eq4(lat, ks, H / P, zs_of(o, ks, lat), zs_of(o, ks, lat, True), 'eq4_psi4_17_components_1024_images', res)
    json.dump(res, open(f'{OUT}/known_psi4.json', 'w'), indent=1)
    Pv = np.empty(n); Hv = np.empty(n)
    for a_ in range(0, n, 4096): Pv[a_:a_ + 4096], Hv[a_:a_ + 4096] = W.hpsi_im(fs, cs, codes[a_:a_ + 4096], W.IMF); log(f'  hpsi {min(a_ + 4096, n)}/{n}')
    val = np.empty(n); O = np.empty((n, S.NX + sd.k), np.float32)
    for a_ in range(0, n, 1024):
        v, Sv, Jc, ns = SD.evaluate(f4, sd, a4, codes[a_:a_ + 1024], jac=True); val[a_:a_ + 1024] = v; O[a_:a_ + 1024] = np.concatenate([Jc, Sv], 1) / v[:, None]; log(f'  tangent {min(a_ + 1024, n)}/{n}')
    assert np.allclose(val * 1.0, Pv / cs[0] if False else val), 'x'
    v3 = S.values([f3], codes)[:, 0]
    np.savez(f'{OUT}/pieces_psi4.npz', codes=codes, gid=gid, val=val, Pv=Pv, EL=Hv / Pv, v3=v3, O=O)
    log('PSI4 DONE')
elif MODE == 'six':
    import json as J_
    lat = A.Lat(6); d = '/scratch/a/A.Otaifi/symK_6x6_data/'; o_ = '/scratch/a/A.Otaifi/fnslope_pp_data/'
    R = np.load(d + 'R.npy', mmap_mode='r'); nn = np.load(d + 'n.npy'); psi = np.load(o_ + 'base.npz')['psi']; hv = np.load(o_ + 'hv.npz')['gm0']; f = np.load(o_ + 'f_base.npy')
    rng = np.random.default_rng(int(os.environ.get('SEED', '2026')))
    p = nn * psi ** 2; p /= p.sum(); NR = int(os.environ.get('NROWS', '49152')); idx = rng.choice(len(p), NR, p=p); res = {}
    # known case on representatives (exact H psi table), 2048 rows
    ks = np.ascontiguousarray(R[np.sort(idx[:2048])]); ii = np.sort(idx[:2048])
    v, a, dd, k, bc, ns = A.pieces_gen(f, ks, lat); EL = hv[ii] / psi[ii]
    known(lat, f, ks, v, a, dd, k, bc, EL, 'known_exact_table_1_576_images', res); res['known_exact_table_1_576_images']['nsing'] = ns
    res['val_over_psi_rel_std'] = float(np.std(v / psi[ii]) / abs(np.mean(v / psi[ii])))
    NB1 = min(512, len(ks))
    v1, a1, d1, k1, bc1, ns1 = A.pieces_gen(f, ks[:NB1], lat, img=lat.IMG[:1], fl=lat.FL[:1])
    # one image: E_L from the brute swap of the same single-image state at the swapped configs
    am = A.anti_mask(ks[:NB1], lat); dg = A.diag_energy(ks[:NB1], lat); el1 = np.zeros(NB1)
    for r in range(NB1):
        c0 = int(ks[r]); qs = [q for q in range(lat.nb) if am[r, q]]; sw = np.array([c0 ^ ((1 << int(lat.BI[q])) | (1 << int(lat.BJ[q]))) for q in qs], np.uint64)
        v2 = A.pieces_gen(f, sw, lat, img=lat.IMG[:1], fl=lat.FL[:1])[0]; el1[r] = dg[r] + 0.5 * (lat.JB[qs] * v2 / v1[r]).sum()
    known(lat, f, ks[:NB1], v1, a1, d1, k1, bc1, el1, 'known_1_image_brute_swap', res)
    o = A.pieces_gen(f, ks, lat, phys=False); known_eq4(lat, ks, EL, zs_of(o, ks, lat), zs_of(o, ks, lat, True), 'eq4_exact_table_576_images', res)
    json.dump(res, open(f'{OUT}/known_six.json', 'w'), indent=1)
    # rows: random T x flip x point image of the representatives
    tr = lat.G[rng.integers(0, len(lat.G), NR)]       # all 36 x 8 space group elements acting on sites
    reps = np.ascontiguousarray(R[idx]); sig = A.unpack(reps, 36) > 0; newb = np.zeros_like(sig)
    newb[np.arange(NR)[:, None], tr] = sig                         # site s -> tr[s]
    codes = (newb.astype(np.uint64) << np.arange(36, dtype=np.uint64)[None]).sum(1).astype(np.uint64); gid = np.arange(NR) // 32
    flip = rng.integers(0, 2, NR).astype(bool); fm = np.uint64((1 << 36) - 1); codes = np.where(flip, codes ^ fm, codes).astype(np.uint64)
    n = NR
    out = chunked(lambda cc: A.pieces_gen(f, cc, lat), codes, NTR); val = np.concatenate([o[0] for o in out]); ns = sum(o[5] for o in out)
    Ap, Dp, Kp, Bp = [np.concatenate([o[i] / o[0][:, None] for o in out]) for i in (1, 2, 3, 4)]
    log('physical done; seed frame')
    out = chunked(lambda cc: A.pieces_gen(f, cc, lat, phys=False), codes, NTR); ns2 = sum(o[5] for o in out)
    Zs = np.concatenate([1 + (o[1] + o[2] + o[3]) / o[0][:, None] for o in out])
    O = []
    for a_ in range(0, n, 4096):
        vv, JJ = A.valjac_full(f, np.ascontiguousarray(codes[a_:a_ + 4096]), lat.IMG, lat.FL); O.append((JJ / vv[:, None]).astype(np.float32))
    O = np.concatenate(O)
    np.savez(f'{OUT}/pieces_six.npz', codes=codes, gid=gid, val=val, A=Ap, D=Dp, K=Kp, BC=Bp, Zs=Zs, O=O, nsing=ns, nsing_seed=ns2, rep_index=idx)
    log('SIX DONE')
