#!/usr/bin/env python3
"""Check shared-contraction one/two-exchange ratios and the false backflow closure.

No fit or sampling. Each check has an intentionally broken counterpart.
Run after lost_part_check.py --phase verify. Output tables stay beside this file.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import time
from pathlib import Path
from lost_part_check import np, linalg, Lattice, Container, orth, dump, table, HERE, DEFAULT


def contraction_tables(f, up, down):
    n = len(f)
    g = np.linalg.inv(f[np.ix_(up, down)])
    a = np.zeros((n, n)); a[np.ix_(down, up)] = g
    b = np.zeros((n, n)); b[down] = g @ f[up]
    c = np.zeros((n, n)); c[:, up] = f[:, down] @ g
    d = f[:, down] @ g @ f[up]
    return a, b, c, d


def ratio(f, tables, edges, broken=False):
    """Q = Q_last ... Q_first = I + V K V^T, r <= 2 here.

    Only <=4 site indices are read from O(N^2) contraction tables; after
    O(N^3) setup each ratio is a determinant of size 2 or 4, independent of N.
    """
    sites = sorted(set(i for edge in edges for i in edge))
    vs = np.zeros((len(sites), len(edges)))
    for k, (i, j) in enumerate(edges):
        vs[sites.index(i), k] = 1
        vs[sites.index(j), k] = -1
    k = -np.eye(len(edges))
    if len(edges) == 2:
        k[1, 0] = vs[:, 1] @ vs[:, 0]
    sub = np.ix_(sites, sites)
    x, y, z, w = [vs.T @ a[sub] @ vs for a in tables]
    t = vs.T @ f[sub] @ vs
    ll = k @ t @ k.T
    if broken:
        ll *= 0  # omit the corner term required by Q f Q^T
    tl = k @ z+.5*ll @ x
    br = y @ k.T+.5*x @ ll
    tr = k @ w @ k.T+.5*k @ z @ ll+.5*ll @ y @ k.T+.25*ll @ x @ ll
    m = np.block([[tl, tr], [x, br]])
    return np.linalg.det(np.eye(len(m))+m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    s = Lattice(3, 4)
    p = Container(s, 'pp', 0.)
    theta = s.start(1201)
    f = s.matrix(theta)
    y, jac = p.raw(theta, True)
    raw, (gfull, _) = p.raw(theta)
    norm = linalg.norm(raw)
    old, _ = orth(np.column_stack([y, jac]))
    delta = np.array([f[perm][:, perm]-f for perm in s.perms])
    linear = np.einsum('xij,bij->xb', gfull, delta, optimize=True)/norm
    seeds = -np.column_stack([y[dest] for dest in s.exchange])
    curvature = seeds-y[:, None]-linear
    total = curvature @ s.couplings
    normal = total-old @ (old.T @ total)
    summed = np.einsum('b,bij->ij', np.sqrt(s.couplings), delta)
    fm = f[s.up[:, :, None], s.down[:, None, :]]
    dm = summed[s.up[:, :, None], s.down[:, None, :]]
    a = np.linalg.solve(fm, dm)
    naive = .5*y*(np.trace(a, axis1=1, axis2=2)**2-np.einsum('xij,xji->x', a, a))
    naive_normal = naive-old @ (old.T @ naive)
    contaminated = linalg.norm(naive_normal-normal)/linalg.norm(normal)
    anatomy = dict(lattice='3x4', state='unoptimized_seed1201',
        raw_curvature_tangent_fraction=float(linalg.norm(old.T @ total)**2/(total @ total)),
        single_deformation_relative_normal_error=float(contaminated),
        single_deformation_cosine=float(normal @ naive_normal/linalg.norm(normal)/linalg.norm(naive_normal)),
        desired_coefficient_rank=s.nb, single_direction_coefficient_rank=1,
        normal_closure_error=float(linalg.norm(-.5*normal-(s.H @ y-old @ (old.T @ (s.H @ y))))))
    assert anatomy['normal_closure_error'] < 1e-10
    assert contaminated > .1
    assert anatomy['raw_curvature_tangent_fraction'] > .01
    jas = y[:, None]*np.array([s.spin[:, i]*s.spin[:, j]
                              for i, j, _ in s.bonds]).T
    bf = s.gates*linear
    normal_bf = bf-old @ (old.T @ bf)
    normal_jas = jas-old @ (old.T @ jas)
    anatomy['backflow_jastrow_identity_error'] = float(linalg.norm(normal_bf-normal_jas))
    anatomy['broken_backflow_equals_zero_error'] = float(linalg.norm(normal_bf))
    assert anatomy['backflow_jastrow_identity_error'] < 1e-10
    assert anatomy['broken_backflow_equals_zero_error'] > .01
    # Full total-spin projection is different from lattice/spin-flip projection.
    # On a singlet, P_{S=0} sigma_i^z sigma_j^z = (4/3) S_i dot S_j.
    spin_projected = jas.copy()
    for total_spin in range(s.n//2, 0, -1):
        spin_projected -= (s.s2 @ spin_projected)/(total_spin*(total_spin+1))
    scalar = np.column_stack([(2/3)*y[dest]-(1/3)*y for dest in s.exchange])
    anatomy['singlet_projected_jastrow_identity_error'] = float(linalg.norm(spin_projected-scalar))
    anatomy['broken_omit_spin_projection_error'] = float(linalg.norm(jas-scalar))
    assert anatomy['singlet_projected_jastrow_identity_error'] < 1e-9
    assert anatomy['broken_omit_spin_projection_error'] > .01
    # Three finite configurations selected deterministically, avoiding singular matrices.
    selected = np.argsort(abs(y))[-3:]
    checks = []
    for ix in selected:
        up, down = s.up[ix], s.down[ix]
        denominator = np.linalg.det(f[np.ix_(up, down)])
        tables = contraction_tables(f, up, down)
        error, broken, pairs = 0., 0., 0
        start = time.perf_counter()
        for b, (i, j, _) in enumerate(s.bonds):
            for c, (k, ll, _) in enumerate(s.bonds):
                # Q_c Q_b acts on f; the site-index permutation has reverse order.
                perm = s.perms[b][s.perms[c]]
                direct = np.linalg.det(f[np.ix_(perm[up], perm[down])])/denominator
                fast = ratio(f, tables, [(i, j), (k, ll)])
                wrong = ratio(f, tables, [(i, j), (k, ll)], broken=True)
                error = max(error, abs(fast-direct))
                broken = max(broken, abs(wrong-direct))
                pairs += 1
        checks.append(dict(configuration=int(s.states[ix]), pairs=pairs,
                           max_error=error, broken_corner_max_error=broken,
                           seconds=float(time.perf_counter()-start)))
        assert error < 1e-10
        assert broken > 1e-2
    # Analytic two independent channels is the known case for the small determinant.
    f0 = np.array([[0., 2.], [2., 0.]])
    known = ratio(f0, contraction_tables(f0, [0], [1]), [(0, 1), (0, 1)])
    assert abs(known-1) < 1e-12
    report = dict(anatomy=anatomy, ratios=checks, double_swap_identity=known,
        verdict='PASS: exact curvature and two-swap contractions; broken closure/corner rejected',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(args.output/'compound_verification.json', report)
    table(args.output/'curvature_counterexample.tsv', [anatomy])
    table(args.output/'two_swap_checks.tsv', checks)
    print(report['verdict'], flush=True)


if __name__ == '__main__':
    main()
