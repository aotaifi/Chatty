"""et6_unit.py: unit tests of et6_lib.fused at 6x6 on random reps: singles vs anat_lib.pieces_gen (seed frame), Jacobian vs valjac_full, singles and doubles vs DIRECT determinants of f[pi U, pi D] summed over images; broken version (corner dropped) must fail."""
import sys, os, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy'))
import anat_lib as A, et6_lib as E
f = np.load('/scratch/a/A.Otaifi/fnslope_pp_data/f_base.npy'); R = np.load('/scratch/a/A.Otaifi/symK_6x6_data/R.npy', mmap_mode='r')
rng = np.random.default_rng(3); idx = np.sort(rng.choice(len(R), int(sys.argv[1]) if len(sys.argv) > 1 else 24, replace=False)); codes = np.ascontiguousarray(R[idx]).astype(np.uint64)
lat = A.Lat(6); NB = lat.nb; MSb, PSb, MMb = E.bond_tables(lat)
pairs = [(0, 1), (0, 5), (3, 40), (80, 100), (10, 12), (0, 36), (7, 79), (30, 31)]; MSd, PSd, MMd, NVd = E.pair_tables(lat, pairs)
out = {}
v, Jac, S, Dbl, ns = E.fused(f, codes, lat.IMG, lat.FL, MSb, PSb, MMb, MSd, PSd, MMd, NVd, 0); out['nsing'] = int(ns)
vb, SA, SD, SK, SBC, _ = A.pieces_gen(f, codes, lat, phys=False); out['val_vs_pieces'] = float(np.abs(v - vb).max() / np.abs(v).max()); Sref = vb[:, None] + SA + SD + SK
out['singles_vs_pieces_gen_rel'] = float(np.abs(S - Sref).max() / np.abs(Sref).max())
v2, jj = A.valjac_full(f, codes, lat.IMG, lat.FL); out['jac_vs_valjac_full_rel'] = float(np.abs(Jac - jj).max() / np.abs(jj).max())
# direct determinants (independent): sum_g e det f[pi U, pi D]
def direct(code, pi):
    tot = 0.0
    for g in range(len(lat.IMG)):
        up = np.array([(int(code) >> int(lat.IMG[g][s])) & 1 for s in range(36)]);
        if lat.FL[g] < 0: up = 1 - up
        U = np.flatnonzero(up == 1); D = np.flatnonzero(up == 0); par = 0; nd = 0
        for s_ in range(36):
            if up[s_]: par += nd
            else: nd += 1
        e = 1.0 - 2.0 * (par & 1); tot += e * np.linalg.det(f[np.ix_(pi[U], pi[D])])
    return tot
errS = 0; errD = 0; scl = 0
for r_ in range(min(6, len(codes))):
    for q in (0, 5, 40, 100):
        errS = max(errS, abs(direct(codes[r_], E.perm_of(lat, q)) - S[r_, q])); scl = max(scl, abs(S[r_, q]))
    for t, (b, c) in enumerate(pairs):
        pb, pc = E.perm_of(lat, b), E.perm_of(lat, c); d = 0.5 * (direct(codes[r_], pb[pc]) + direct(codes[r_], pc[pb])); errD = max(errD, abs(d - Dbl[r_, t])); scl = max(scl, abs(d))
out['singles_vs_direct_rel'] = errS / scl; out['doubles_vs_direct_rel'] = errD / scl
vb2, Jb, Sb, Db, _ = E.fused(f, codes, lat.IMG, lat.FL, MSb, PSb, MMb, MSd, PSd, MMd, NVd, 1)
out['broken_doubles_rel_diff'] = float(np.abs(Db - Dbl).max() / np.abs(Dbl).max()); out['broken_singles_rel_diff'] = float(np.abs(Sb - S).max() / np.abs(S).max())
print(json.dumps(out, indent=1)); ok = out['singles_vs_pieces_gen_rel'] < 1e-9 and out['jac_vs_valjac_full_rel'] < 1e-9 and out['singles_vs_direct_rel'] < 1e-9 and out['doubles_vs_direct_rel'] < 1e-9 and out['broken_doubles_rel_diff'] > 1e-3
print('UNIT ' + ('PASS' if ok else 'FAIL'))
