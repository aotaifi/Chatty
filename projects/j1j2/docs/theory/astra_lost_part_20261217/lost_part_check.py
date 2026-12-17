#!/usr/bin/env python3
"""CPU full-enumeration anatomy and fixed-cost stored-round checks.

Adapted from ../astra_growth_rule_20261215/{growth_rule_check,rectangular_point}.py
and ../astra_loop_principle_20261214/exact_check.py. No sampling or cluster jobs.
See THEORY_BEFORE_RUN.md. Raw arrays go only to --scratch.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
import scipy
from scipy import linalg, sparse, optimize
from scipy.sparse.linalg import eigsh, lobpcg

HERE = Path(__file__).resolve().parent
DEFAULT = Path('/scratch/a/A.Otaifi/astra/2026-12-17_j1j2_lost_part')


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist()
                              if isinstance(x, np.ndarray) else x.item()) + '\n')


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def normalize(x, j=None):
    norm = linalg.norm(x)
    y = x / norm
    return y if j is None else (y, (j - y[:, None]*(y @ j)[None, :])/norm)


def orth(x, scale=None, tol=1e-9):
    u, s, _ = linalg.svd(x, full_matrices=False)
    if not len(s):
        return u, s
    cutoff = tol*(s[0] if scale is None else scale)
    return u[:, s > cutoff], s


def cofactors(m):
    """Polynomial derivative; SVD fallback from the checked sibling code."""
    det = np.linalg.det(m)
    cof = np.empty_like(m)
    good = np.abs(det) > 1e-12*np.maximum(1., np.max(abs(m), axis=(1, 2)))**m.shape[1]
    cof[good] = det[good, None, None]*np.linalg.inv(m[good]).transpose(0, 2, 1)
    if np.any(~good):
        u, s, vh = np.linalg.svd(m[~good])
        prod = np.stack([np.prod(np.delete(s, k, axis=1), axis=1)
                         for k in range(m.shape[1])], axis=1)
        cof[~good] = (np.linalg.det(u)*np.linalg.det(vh))[:, None, None]*np.einsum(
            'nik,nk,nkj->nij', u, prod, vh)
    return det, cof


class Lattice:
    def __init__(self, lx, ly, bonds=None):
        self.lx, self.ly, self.n = lx, ly, lx*ly
        n = self.n
        self.states = np.array([sum(1 << i for i in c)
                                for c in itertools.combinations(range(n), n//2)], np.int64)
        self.dim = len(self.states)
        lookup = np.full(1 << n, -1, int)
        lookup[self.states] = np.arange(self.dim)
        self.spin = 2*((self.states[:, None] >> np.arange(n)) & 1)-1
        self.up = np.nonzero(self.spin > 0)[1].reshape(self.dim, n//2)
        self.down = np.nonzero(self.spin < 0)[1].reshape(self.dim, n//2)
        # Fixed fermion ordering, no Marshall transformation.
        self.parity = (-1.)**self.up.sum(axis=1)
        self.ii, self.jj = np.triu_indices(n, 1)
        self.p = len(self.ii)
        index = np.zeros((n, n), int)
        index[self.ii, self.jj] = index[self.jj, self.ii] = np.arange(self.p)
        self.index = index[self.up[:, :, None], self.down[:, None, :]]
        self.dist = np.empty((n, n), int)
        for i, j in itertools.product(range(n), repeat=2):
            dx = min(abs(i % lx-j % lx), lx-abs(i % lx-j % lx))
            dy = min(abs(i // lx-j // lx), ly-abs(i // lx-j // lx))
            self.dist[i, j] = dx*dx+dy*dy
        if bonds is None:
            unique = {}
            for i in range(n):
                x, y = i % lx, i // lx
                for j, coupling in [((x+1) % lx+lx*y, 1.),
                                    (x+lx*((y+1) % ly), 1.),
                                    ((x+1) % lx+lx*((y+1) % ly), .5),
                                    ((x-1) % lx+lx*((y+1) % ly), .5)]:
                    edge = tuple(sorted((i, j)))
                    assert i != j
                    unique[edge] = unique.get(edge, 0.)+coupling
            bonds = [(i, j, coupling) for (i, j), coupling in unique.items()]
        self.bonds = bonds
        self.nb = len(bonds)
        self.couplings = np.array([v for _, _, v in bonds])
        self.perms, self.exchange, gates = [], [], []
        rows, cols, values = [], [], []
        diagonal = np.zeros(self.dim)
        for i, j, coupling in bonds:
            perm = np.arange(n)
            perm[i], perm[j] = perm[j], perm[i]
            self.perms.append(perm)
            anti = self.spin[:, i] != self.spin[:, j]
            dest = self.states.copy()
            dest[anti] ^= (1 << i) | (1 << j)
            self.exchange.append(lookup[dest])
            gates.append(anti.astype(float))
            rr = np.flatnonzero(anti)
            rows.extend(rr)
            cols.extend(lookup[dest[rr]])
            values.extend(np.full(len(rr), coupling/2))
            diagonal += coupling/4*self.spin[:, i]*self.spin[:, j]
        self.gates = np.array(gates).T
        self.exchange = np.array(self.exchange)
        self.off = sparse.csr_matrix((values, (rows, cols)), shape=(self.dim,)*2)
        self.H = self.off+sparse.diags(diagonal)
        self.diagonal = diagonal
        self.e0, vec = eigsh(self.H, k=1, which='SA', tol=2e-12,
                            v0=np.random.default_rng(413).normal(size=self.dim))
        self.e0, self.gs = float(self.e0[0]), vec[:, 0]
        self.edres = linalg.norm(self.H @ self.gs-self.e0*self.gs)
        self.s2 = self.total_spin(lookup)

    def total_spin(self, lookup):
        rows, cols = [], []
        diagonal = np.full(self.dim, 3*self.n/4)
        for i in range(self.n):
            for j in range(i+1, self.n):
                diagonal += .5*self.spin[:, i]*self.spin[:, j]
                rr = np.flatnonzero(self.spin[:, i] != self.spin[:, j])
                rows.extend(rr)
                cols.extend(lookup[self.states[rr] ^ (1 << i) ^ (1 << j)])
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                 shape=(self.dim,)*2)+sparse.diags(diagonal)

    def matrix(self, z):
        f = np.zeros((self.n, self.n))
        f[self.ii, self.jj] = f[self.jj, self.ii] = z[:self.p]
        return f

    def start(self, seed):
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(self.n, self.n))
        f = ((self.dist == 1)+.22*(self.dist == 2)-.13*(self.dist == 4)
             +.07*(self.dist == 5)+.2*(noise+noise.T)/2)
        return f[self.ii, self.jj]

    def fn(self, y):
        if np.min(abs(y)) < 1e-16:
            raise FloatingPointError('FN guide has an exact/numerically unresolved zero')
        coo = self.off.tocoo()
        bad = coo.data*y[coo.row]*y[coo.col] > 0
        c = sparse.csr_matrix((coo.data[bad], (coo.row[bad], coo.col[bad])),
                              shape=self.H.shape)
        v = (c @ y)/y
        hfn = self.H-c+sparse.diags(v)
        # Positive diagonal spikes near nodes do not slow a preconditioned solve.
        pre = sparse.diags(1/(hfn.diagonal()-self.e0+1))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            ev, phi = lobpcg(hfn, y[:, None], M=pre, largest=False,
                             tol=2e-9, maxiter=600)
        phi = phi[:, 0]
        res = linalg.norm(hfn @ phi-ev[0]*phi)
        if res > 2e-7:
            ev, vec = eigsh(hfn, k=1, sigma=self.e0-1, which='LM', v0=y, tol=2e-11)
            phi = vec[:, 0]
            res = linalg.norm(hfn @ phi-ev[0]*phi)
        assert res < 2e-7, res
        evar = float(y @ (self.H @ y))
        assert self.e0-1e-8 <= ev[0] <= evar+1e-8
        return dict(efn=float(ev[0]), fn_residual=float(res),
                    fn_identity=float(linalg.norm(hfn @ y-self.H @ y)),
                    min_abs_guide=float(min(abs(y)))), phi


class Container:
    def __init__(self, lattice, kind, anchor):
        self.s, self.kind, self.anchor = lattice, kind, anchor
        self.npar = lattice.p+({'pp': 0, 'lanczos_pp': 1,
                                'exchange_backflow': lattice.nb}[kind])

    def raw(self, z, want_jac=False):
        s = self.s
        f = s.matrix(z)
        delta = np.array([f[p][:, p]-f for p in s.perms]) if self.kind == 'exchange_backflow' else None
        if delta is not None:
            weights = s.gates*z[s.p:][None, :]
            full = f+np.einsum('xb,bij->xij', weights, delta, optimize=True)
            m = full[np.arange(s.dim)[:, None, None], s.up[:, :, None], s.down[:, None, :]]
        else:
            m = f[s.up[:, :, None], s.down[:, None, :]]
        det, cof = cofactors(m)
        d = s.parity*det
        gfull = np.zeros((s.dim, s.n, s.n))
        gfull[np.arange(s.dim)[:, None, None], s.up[:, :, None], s.down[:, None, :]] = s.parity[:, None, None]*cof
        if self.kind == 'lanczos_pp':
            kd = s.H @ d-self.anchor*d
            out = d+z[-1]*kd
        else:
            out = d
        if not want_jac:
            return out, (gfull, delta)
        if delta is not None:
            jtheta = s.gates*np.einsum('xij,bij->xb', gfull, delta, optimize=True)
            gf = gfull.copy()
            for b, perm in enumerate(s.perms):
                gf += weights[:, b, None, None]*(gfull[:, perm][:, :, perm]-gfull)
            jf = gf[:, s.ii, s.jj]+gf[:, s.jj, s.ii]
            return normalize(out, np.column_stack([jf, jtheta]))
        jf = gfull[:, s.ii, s.jj]+gfull[:, s.jj, s.ii]
        if self.kind == 'lanczos_pp':
            jf = jf+z[-1]*(s.H @ jf-self.anchor*jf)
            jf = np.column_stack([jf, kd])
        return normalize(out, jf)

    def evaluate(self, z):
        return normalize(self.raw(z)[0])

    def objective(self, z, target=None):
        s = self.s
        raw, (gfull, delta) = self.raw(z)
        norm = linalg.norm(raw)
        y = raw/norm
        if target is None:
            hy = s.H @ y
            value = float(y @ hy)
            adj = 2*(hy-value*y)/norm
        else:
            overlap = float(y @ target)
            value = float(np.sum((y-target)**2))
            adj = -2*(target-overlap*y)/norm
        extras = []
        if self.kind == 'lanczos_pp':
            f = s.matrix(z)
            d = s.parity*np.linalg.det(f[s.up[:, :, None], s.down[:, None, :]])
            extras = [float(adj @ (s.H @ d-self.anchor*d))]
            adj = adj+z[-1]*(s.H @ adj-self.anchor*adj)
        gsum = np.einsum('x,xij->ij', adj, gfull, optimize=True)
        if delta is not None:
            gated = np.einsum('xb,xij->bij', adj[:, None]*s.gates, gfull, optimize=True)
            extras = np.einsum('bij,bij->b', gated, delta)
            for b, perm in enumerate(s.perms):
                gsum += z[s.p+b]*(gated[b][perm][:, perm]-gated[b])
        grad = np.r_[gsum[s.ii, s.jj]+gsum[s.jj, s.ii], extras]
        return value, grad


def fit(model, z, target, maxiter, trace):
    def fun(t):
        value, gradient = model.objective(t, target)
        trace.append((value, float(linalg.norm(gradient))))
        return value, gradient
    result = optimize.minimize(fun, z, jac=True, method='L-BFGS-B',
        options=dict(maxiter=maxiter, maxls=35, maxcor=25, ftol=2e-13, gtol=2e-8))
    return result


def capture(old, cols, residual):
    scale = linalg.svdvals(cols)[0] if cols.shape[1] else 1.
    w = cols-old @ (old.T @ cols)
    q, singular = orth(w, scale=max(scale, 1e-30))
    den = float(residual @ residual)
    share = float(linalg.norm(q.T @ residual)**2/den) if den > 1e-22 else np.nan
    return share, q.shape[1], w


def greedy(w, residual):
    work = w.copy()
    rem = residual.copy()
    norm0 = float(rem @ rem)
    kept, result = [], []
    for k in range(w.shape[1]):
        norms = np.sum(work*work, axis=0)
        scores = np.divide((work.T @ rem)**2, norms, out=np.zeros(len(norms)), where=norms > 1e-20)
        b = int(np.argmax(scores))
        if scores[b] < 1e-20*max(norm0, 1):
            break
        unit = work[:, b]/np.sqrt(norms[b])
        rem -= unit*(unit @ rem)
        work -= unit[:, None]*(unit @ work)[None, :]
        kept.append(b)
        result.append(dict(k=k+1, share=1-float(rem @ rem)/norm0, bond=b))
    return result


def anatomy(s, theta, prefix, output, scratch):
    p = Container(s, 'pp', 0.)
    y, jac = p.raw(theta, True)
    old, _ = orth(np.column_stack([y, jac]))
    r = s.H @ y-float(y @ (s.H @ y))*y
    rp = r-old @ (old.T @ r)
    seeds = -np.column_stack([y[dest] for dest in s.exchange])
    bond_share, rank, w = capture(old, seeds, rp)
    bf = Container(s, 'exchange_backflow', 0.)
    _, jb = bf.raw(np.r_[theta, np.zeros(s.nb)], True)
    bf_share, bf_rank, _ = capture(old, jb[:, s.p:], rp)
    # Two-spin local factors are a low-ranked comparator, not a top candidate.
    jas = y[:, None]*np.array([s.spin[:, i]*s.spin[:, j] for i, j, _ in s.bonds]).T
    jas_share, _, _ = capture(old, jas, rp)
    trace = (greedy(w, rp) if float(rp @ rp) >= 1e-10 else
             [dict(k=-1, share=np.nan, bond=-1,
                   status='near_eigenstate_not_a_capture_measurement')])
    table(output/f'{prefix}_greedy.tsv', trace)
    order = np.argsort(y*y)
    cum = np.cumsum(y[order]**2)
    low = np.clip((.1-np.r_[0., cum[:-1]])/np.maximum(y[order]**2, 1e-300), 0, 1)
    # Local regression ceiling for a bond column: conditional expectation of
    # its normal score given spins within distance one of either endpoint.
    local = []
    for b in range(min(s.nb, 8)):
        i, j, _ = s.bonds[b]
        patch = np.flatnonzero((s.dist[i] <= 1) | (s.dist[j] <= 1))
        key = (((s.spin[:, patch]+1)//2)*(1 << np.arange(len(patch)))).sum(axis=1)
        mass = np.bincount(key, weights=y*y)
        moment = np.bincount(key, weights=y*w[:, b], minlength=len(mass))
        explained = np.sum(np.divide(moment*moment, mass, out=np.zeros_like(mass), where=mass > 0))
        local.append(explained/max(float(w[:, b] @ w[:, b]), 1e-30))
    row = dict(lattice=f'{s.lx}x{s.ly}', dimension=s.dim, bonds=s.nb,
               tangent_rank=old.shape[1]-1, residual_norm2=float(r @ r),
               lost_norm2=float(rp @ rp), tangent_share=1-float(rp @ rp)/float(r @ r),
               all_bonds_share=bond_share, bond_rank=rank,
               backflow_share=bf_share, backflow_rank=bf_rank, jastrow_share=jas_share,
               lanczos_pp_share=1., k50=next((v['k'] for v in trace if v['share'] >= .5), -1),
               low_born_decile_share=float(np.sum(low*rp[order]**2)/(rp @ rp)),
               radius1_bond_conditional_mean_share=float(np.mean(local)),
               closure_error=float(linalg.norm(-s.couplings.sum()/4*y-.5*seeds @ s.couplings-s.H @ y)))
    row['status'] = 'nonzero_residual'
    if float(rp @ rp) < 1e-10:
        row['status'] = 'near_eigenstate_no_meaningful_capture_fraction'
        for key in ('tangent_share', 'all_bonds_share', 'backflow_share', 'jastrow_share',
                    'lanczos_pp_share', 'low_born_decile_share',
                    'radius1_bond_conditional_mean_share'):
            row[key] = np.nan
        row['k50'] = -1
    np.savez_compressed(scratch/f'{prefix}_anatomy.npz', theta=theta, y=y, residual=rp,
                        tangent=jac, seeds=seeds, backflow_columns=jb[:, s.p:])
    table(output/f'{prefix}_anatomy.tsv', [row])
    return row


def structural_checks():
    rng = np.random.default_rng(913)
    checks = {}
    m = rng.normal(size=(5, 5))+3*np.eye(5)
    u, v = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    change = u @ v.T
    a = np.linalg.solve(m, change)
    exact = np.linalg.det(m+change)
    quadratic = np.linalg.det(m)*(1+np.trace(a)+.5*(np.trace(a)**2-np.trace(a @ a)))
    broken = np.linalg.det(m)*(1+np.trace(a)+.5*np.trace(a)**2)
    checks['rank2_identity_error'] = abs(exact-quadratic)
    checks['broken_omit_trace_contraction_error'] = abs(exact-broken)
    assert checks['rank2_identity_error'] < 1e-9
    assert checks['broken_omit_trace_contraction_error'] > 1e-2
    # Jacobi complementary-minor identity at a simple determinant node.
    eps = np.array([1e-2, 1e-4, 1e-6])
    vals = []
    for e in eps:
        f = np.diag([e, 1., 2.])
        uu = np.eye(3)[:, :2]
        mm = uu.T @ np.linalg.inv(f) @ uu
        vals.append(np.linalg.det(f)*np.linalg.det(mm))
    checks['node_polynomial_values'] = vals
    checks['broken_double_pole_values'] = (2/eps).tolist()
    assert np.max(abs(np.array(vals)-2)) < 1e-10
    singular = np.diag([0., 1., 2.])[None, :, :]
    _, cof = cofactors(singular)
    checks['singular_cofactor_error'] = float(linalg.norm(cof[0]-np.diag([2., 0., 0.])))
    assert checks['singular_cofactor_error'] < 1e-12
    # Two rank-one channels: diagonal desired coefficients versus forced cross terms.
    b1, b2 = np.diag([1., 0.]), np.diag([0., 1.])
    one = np.linalg.det(np.eye(2)+b1+b2)-1-np.trace(b1+b2)
    separate = sum(np.linalg.det(np.eye(2)+b)-1-np.trace(b) for b in [b1, b2])
    checks['cross_channel_term'] = float(one-separate)
    assert abs(one-separate-1) < 1e-12
    # Fragment spectrum of a globally truncated sum at fixed local correction.
    fragments = []
    t = .2
    for count in (2, 4, 8, 16, 32, 64):
        fidelity_sum_product = (1+count*t*t)/(1+t*t)**count
        fragments.append(dict(fragments=count, local_step=t,
                              sum_product_fidelity=fidelity_sum_product,
                              k_for_half_one_step=int(np.ceil(count/2))))
    checks['fragments'] = fragments
    # For two fragments omitted |11> amplitude is exactly t^2.
    product = np.kron([1., t], [1., t])
    linear = np.array([1., t, t, 0.])
    checks['fragment_missing_product_norm'] = float(linalg.norm(product-linear))
    assert abs(linalg.norm(product-linear)-t*t) < 1e-14
    return checks


def verify(args):
    checks = structural_checks()
    dimer = Lattice(2, 1, [(0, 1, 1.)])
    yd = Container(dimer, 'pp', 0.).evaluate(np.array([1.]))
    checks['known_dimer_energy'] = float(yd @ (dimer.H @ yd))
    assert abs(checks['known_dimer_energy']+.75) < 1e-12
    s = Lattice(4, 4)
    p = Container(s, 'pp', 0.)
    theta = s.start(1201)
    y = p.evaluate(theta)
    checks['known_4x4_E0_per_site'] = s.e0/16
    assert abs(s.e0/16+.528620209462178) < 1e-11
    # Compare independently ordered, physical-basis H against sibling Marshall H.
    sys.path.insert(0, str(HERE.parent/'astra_loop_principle_20261214'))
    from exact_check import build_lattice
    hs, _, _, _, _ = build_lattice(args.scratch)
    suba = np.array([(i % 4+i//4) % 2 == 0 for i in range(16)])
    gauge = (-1.)**(((s.spin[:, suba]+1)//2).sum(axis=1))
    mg = sparse.diags(gauge)
    checks['sibling_H_error'] = float(sparse.linalg.norm(mg @ hs @ mg-s.H))
    assert checks['sibling_H_error'] < 1e-12
    checks['singlet_norm'] = float(linalg.norm(s.s2 @ y))
    assert checks['singlet_norm'] < 1e-11
    seeds = np.column_stack([p.evaluate(s.matrix(theta)[perm][:, perm][s.ii, s.jj])
                             for perm in s.perms])
    direct = -np.column_stack([y[dest] for dest in s.exchange])
    checks['exchange_seed_error'] = float(linalg.norm(seeds-direct))
    rhs = -s.couplings.sum()/4*y-.5*seeds @ s.couplings
    bad = -s.couplings.sum()/4*y+.5*seeds @ s.couplings
    checks['exchange_identity_error'] = float(linalg.norm(rhs-s.H @ y))
    checks['broken_exchange_sign_error'] = float(linalg.norm(bad-s.H @ y))
    assert checks['exchange_seed_error'] < 1e-10
    assert checks['exchange_identity_error'] < 1e-10
    assert checks['broken_exchange_sign_error'] > 1
    fd, phi = s.fn(y)
    checks['fn'] = fd
    assert fd['fn_identity'] < 1e-11
    coo = s.off.tocoo()
    mask = y[coo.row]*y[coo.col] > 0
    c = sparse.csr_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=s.H.shape)
    checks['broken_fn_missing_diagonal_identity_error'] = float(linalg.norm(c @ y))
    assert checks['broken_fn_missing_diagonal_identity_error'] > .01
    gradients = []
    # Smaller lattice for gradient tests; full checks include nonzero BF parameters.
    ss = Lattice(2, 6)
    rng = np.random.default_rng(771)
    for kind in ('pp', 'lanczos_pp', 'exchange_backflow'):
        model = Container(ss, kind, -5.)
        z = np.r_[ss.start(7), .025*rng.normal(size=model.npar-ss.p)]
        target = normalize(rng.normal(size=ss.dim))
        direction = rng.normal(size=len(z)); direction /= linalg.norm(direction)
        value, gradient = model.objective(z, target)
        h = 2e-6
        finite = (model.objective(z+h*direction, target)[0]-model.objective(z-h*direction, target)[0])/(2*h)
        yy, jj = model.raw(z, True)
        fj = (model.evaluate(z+h*direction)-model.evaluate(z-h*direction))/(2*h)
        error = abs(finite-gradient @ direction)
        jerr = linalg.norm(fj-jj @ direction)
        broken = abs(finite)  # intentionally replace gradient by zero
        gradients.append(dict(kind=kind, gradient_error=error, jacobian_error=jerr,
                              broken_zero_gradient_error=broken))
        assert error < 1e-7 and jerr < 1e-7
        assert broken > 1e-5
    checks['gradients'] = gradients
    checks['verdict'] = 'PASS: known cases pass; all deliberately broken controls fail'
    checks['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dump(args.output/'verification.json', checks)
    table(args.output/'fragment_scaling.tsv', checks['fragments'])
    print(checks['verdict'], flush=True)


def run(args):
    for geometry in args.lattices:
        lx, ly = map(int, geometry.split('x'))
        s = Lattice(lx, ly)
        for seed in args.seeds:
            prefix = f'{geometry}_s{seed}'
            start = time.time()
            pp = Container(s, 'pp', 0.)
            z0 = s.start(seed)
            base_trace = []
            result = fit(pp, z0, None, args.base_iterations, base_trace)
            theta = result.x
            base = pp.evaluate(theta)
            anchor = float(base @ (s.H @ base))
            info = anatomy(s, theta, prefix, args.output, args.scratch)
            info.update(base_success=bool(result.success), base_iterations=result.nit,
                        base_gradient=float(linalg.norm(result.jac)),
                        evar_per_site=anchor/s.n, exact_per_site=s.e0/s.n,
                        ed_residual=float(s.edres), seed=seed)
            table(args.output/f'{prefix}_anatomy.tsv', [info])
            np.savez_compressed(args.scratch/f'{prefix}_base.npz', theta=theta,
                                y=base, trace=np.array(base_trace), initial=z0)
            print(json.dumps(dict(stage='base', prefix=prefix, **info)), flush=True)
            if info['status'] != 'nonzero_residual':
                dump(args.scratch/f'{prefix}_skip.json', info)
                continue
            for kind in args.containers:
                model = Container(s, kind, anchor)
                z = np.r_[theta, np.zeros(model.npar-s.p)]
                rows, zs, ys, traces = [], [], [], []
                for stage in range(args.rounds+1):
                    y, jac = model.raw(z, True)
                    evar = float(y @ (s.H @ y))
                    residual = s.H @ y-evar*y
                    qt, sing = orth(jac)
                    share = float(linalg.norm(qt.T @ residual)**2/(residual @ residual))
                    fn, phi = s.fn(y)
                    row = dict(lattice=geometry, seed=seed, container=kind, round=stage,
                        evar_per_site=evar/s.n, efn_per_site=fn['efn']/s.n,
                        exact_per_site=s.e0/s.n, variance=float(residual @ residual),
                        tangent_step_share=share, tangent_rank=qt.shape[1],
                        total_spin2=float(y @ (s.s2 @ y)),
                        fn_residual=fn['fn_residual'], fn_identity=fn['fn_identity'],
                        min_abs_guide=fn['min_abs_guide'])
                    if stage:
                        oldy = ys[-1]
                        row.update(fit_loss=float(result.fun), fit_gradient=float(linalg.norm(result.jac)),
                            fit_success=bool(result.success), fit_iterations=result.nit,
                            fit_message=str(result.message),
                            target_step_norm2=float(np.sum((target-oldy)**2)),
                            stored_step_norm2=float(np.sum((y-oldy)**2)),
                            kept_finite_step=1-float(result.fun)/max(float(np.sum((target-oldy)**2)), 1e-30),
                            sign_change_old_born=float(np.sum(oldy[y*oldy < 0]**2)),
                            overlap_to_start=float(base @ y)**2)
                    rows.append(row)
                    zs.append(z.copy()); ys.append(y.copy())
                    table(args.output/f'{prefix}_{kind}_rounds.tsv', rows)
                    print(json.dumps(row), flush=True)
                    if stage == args.rounds:
                        break
                    target = normalize(y-args.tau*residual)
                    trace = []
                    result = fit(model, z, target, args.fit_iterations, trace)
                    # The incumbent is feasible. A failed optimizer may not make
                    # its fit worse; retain it and expose that outcome if needed.
                    initial_loss = float(np.sum((y-target)**2))
                    if result.fun > initial_loss+1e-12:
                        raise RuntimeError('Fit worse than feasible incumbent')
                    z = result.x
                    traces.append(trace)
                np.savez_compressed(args.scratch/f'{prefix}_{kind}_rounds.npz',
                    theta=np.array(zs), y=np.array(ys), anchor=anchor,
                    traces=np.array(traces, dtype=object), final_fn_phi=phi)
            dump(args.scratch/f'{prefix}_run.json', dict(seconds=time.time()-start,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                numpy=np.__version__, scipy=scipy.__version__,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['verify', 'run', 'all'], default='all')
    parser.add_argument('--scratch', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--lattices', nargs='+', default=['3x4', '4x4'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1201])
    parser.add_argument('--containers', nargs='+', default=['pp', 'lanczos_pp', 'exchange_backflow'])
    parser.add_argument('--base-iterations', type=int, default=180)
    parser.add_argument('--fit-iterations', type=int, default=140)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--tau', type=float, default=.08)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.phase in ('verify', 'all'):
        verify(args)
    if args.phase in ('run', 'all'):
        run(args)


if __name__ == '__main__':
    main()
