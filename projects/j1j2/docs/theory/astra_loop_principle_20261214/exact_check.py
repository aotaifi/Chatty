#!/usr/bin/env python3
"""Reproducible, exact-sum 4x4 J1-J2 fixed-node/overlap-loop check."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse, linalg, optimize
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = Path('/scratch/a/A.Otaifi/astra/2026-12-14_j1j2_loop_principle')


def build_lattice(cache):
    states = np.array([sum(1 << i for i in c) for c in itertools.combinations(range(16), 8)], dtype=np.int64)
    lookup = np.full(1 << 16, -1, dtype=int)
    lookup[states] = np.arange(len(states))
    spin = 2 * ((states[:, None] >> np.arange(16)) & 1) - 1
    nn, nnn = [], []
    for y in range(4):
        for x in range(4):
            i = x + 4*y
            nn += [(i, (x+1) % 4 + 4*y), (i, x + 4*((y+1) % 4))]
            nnn += [(i, (x+1) % 4 + 4*((y+1) % 4)), (i, (x-1) % 4 + 4*((y+1) % 4))]
    assert len(set(tuple(sorted(b)) for b in nn + nnn)) == 64
    feats = np.column_stack([sum(spin[:, i]*spin[:, j] for i, j in bonds) for bonds in (nn, nnn)]).astype(float)
    diagonal = feats[:, 0]/4 + feats[:, 1]/8
    operators = []
    for bonds, coupling in ((nn, 1.), (nnn, .5)):
        rr, cc, vv = [], [], []
        for i, j in bonds:
            rows = np.flatnonzero(spin[:, i] != spin[:, j])
            rr.extend(rows)
            cc.extend(lookup[states[rows] ^ (1 << i) ^ (1 << j)])
            vv.extend(np.full(len(rows), coupling/2))
        operators.append(sparse.coo_matrix((vv, (rr, cc)), shape=(len(states),)*2).tocsr())
    B, Q = operators
    H = sparse.diags(diagonal) - B + Q  # Marshall-gauged Hamiltonian
    assert (H-H.T).nnz == 0
    np.savez_compressed(cache/'lattice.npz', states=states, features=feats, diagonal=diagonal)
    return H, B, Q, diagonal, feats


class Model:
    def __init__(self, H, B, Q, diagonal, features, dim):
        self.H, self.B, self.Q, self.diagonal = H, B, Q, diagonal
        self.F = features[:, :dim]
        self.dim = dim
        self.last_b = None
        self.n_fn = 0
        self.max_residual = 0.

    def amplitude(self, theta):
        z = self.F @ np.asarray(theta)
        z -= np.max(z)
        a = np.exp(z)
        if np.min(a) < 1e-250:
            raise FloatingPointError('Guide dynamic range exceeds numerical safety bound')
        return a / np.linalg.norm(a)

    def var(self, theta):
        a = self.amplitude(theta)
        Ha = self.H @ a
        e = a @ Ha
        grad = 2 * self.F.T @ (a*(Ha-e*a))
        return float(e), grad

    def data(self, theta):
        a = self.amplitude(theta)
        p = a*a
        el = (self.H @ a)/a
        e = float(p @ el)
        K = (self.B @ a)/a
        V = (self.Q @ a)/a
        M = sparse.diags(self.diagonal + V) - self.B
        val, vec = eigsh(M, k=1, which='SA', v0=a if self.last_b is None else self.last_b,
                         tol=2e-12, maxiter=5000)
        b = vec[:, 0]
        if b.sum() < 0:
            b = -b
        ef = float(val[0])
        res = float(np.linalg.norm(M@b-ef*b))
        self.max_residual = max(self.max_residual, res)
        self.n_fn += 1
        self.last_b = b
        rho = b*b
        # Exact HF derivative with respect to the guide's log amplitudes.
        gu = a*(self.Q@(rho/a)) - rho*V
        g = self.F.T @ gu
        Fc = self.F - p @ self.F
        S = Fc.T @ (p[:, None]*Fc)
        return dict(theta=np.asarray(theta), a=a, p=p, el=el, e=e, K=K, V=V,
                    ef=ef, b=b, gu=gu, g=g, Fc=Fc, S=S, residual=res,
                    identity_error=float(np.max(np.abs(M@a-self.H@a))))

    def fn(self, theta):
        d = self.data(theta)
        return d['ef'], d['g']

    def target(self, d, c, mode):
        a, R = d['a'], d['el']-d['e']
        denom = d['K'] + d['el']-d['ef']
        if np.min(denom) <= 0 or np.min(d['K']) <= 0:
            raise FloatingPointError('Nonpositive FN denominator or K')
        f = (d['K']/denom)**c
        tau = 0.
        if mode == 'opt':
            u, v = f*a, -f*R*a
            basis = np.column_stack([u, v])
            gram = basis.T @ basis
            ham = basis.T @ (self.H @ basis)
            ev, coeff = linalg.eigh(ham, gram)
            candidates = [(float(ham[0, 0]/gram[0, 0]), 0.),
                          (float(ham[1, 1]/gram[1, 1]), np.inf)]
            for col in coeff.T:
                tt = col[1]/col[0]
                if tt >= 0:
                    z = np.array([1., tt])
                    candidates.append((float(z@ham@z/(z@gram@z)), float(tt)))
            tau = min(candidates)[1]
        w = -R*f if np.isinf(tau) else (1-tau*R)*f
        target = a*w
        target /= np.linalg.norm(target)
        # Use the raw w specified in the question for all linear-response diagnostics.
        D = w - d['p']@w
        force = d['Fc'].T @ (d['p']*D)
        direction = linalg.solve(d['S'], force, assume_a='pos')
        return dict(tau=tau, w=w, target=target, D=D, force=force, direction=direction,
                    target_e=float(target@(self.H@target)), denom_min=float(min(denom)),
                    negative_mass=float(d['p'][w < 0].sum()), mean_w=float(d['p']@w))

    def fit(self, theta, target, multistart=False):
        def loss(t):
            a = self.amplitude(t)
            p = a*a
            overlap = a@target
            dov = self.F.T@(a*target) - (p@self.F)*overlap
            return -overlap**2, -2*overlap*dov
        initial = loss(theta)
        if np.max(np.abs(initial[1])) < 2e-12:
            return np.array(theta), float(-initial[0]), 0.
        starts = [np.array(theta)]
        if multistart:
            starts += [np.zeros(self.dim), np.array(theta)+.15, np.array(theta)-.15]
        results = [optimize.minimize(loss, x, jac=True, method='BFGS',
                                   options={'gtol': 2e-11, 'maxiter': 200}) for x in starts]
        best = min(results, key=lambda x:x.fun)
        # Gradient roots remove line-search roundoff once a maximum is located.
        root = optimize.root(lambda x:loss(x)[1], best.x, tol=1e-10)
        if np.linalg.norm(root.x-best.x) < 1e-4 and loss(root.x)[0] <= best.fun+1e-13:
            best.x = root.x
        return best.x, float(-loss(best.x)[0]), float(np.max(np.abs(loss(best.x)[1])))


def serial(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    raise TypeError(type(obj))


def row(name, point, d, e0, **extra):
    return dict(model=name, point=point, theta=d['theta'], Evar=d['e'], EFN=d['ef'],
                evar=d['e']/16, efn=d['ef']/16, dvar=(d['e']-e0)/16,
                dfn=(d['ef']-e0)/16, fn_grad_inf=float(np.max(np.abs(d['g']))), **extra)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--max-rounds', type=int, default=240)
    parser.add_argument('--output', type=Path, default=HERE/'results.json')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    start = time.time()
    H, B, Q, diagonal, features = build_lattice(args.cache)
    rng = np.random.default_rng(20261214)
    eigchecks = []
    for seed in range(2):
        ev, vec = eigsh(H, k=1, which='SA', v0=rng.normal(size=H.shape[0]), tol=1e-13)
        eigchecks.append(dict(energy=float(ev[0]), residual=float(np.linalg.norm(H@vec[:,0]-ev[0]*vec[:,0]))))
    e0 = eigchecks[0]['energy']
    np.save(args.cache/'exact_ground.npy', vec[:,0])
    results = dict(E0=e0, e0=e0/16, dimension=H.shape[0], exact_checks=eigchecks,
                   software={'numpy':np.__version__, 'scipy':scipy.__version__}, rows=[],
                   first_order=[], checks={}, optima={}, trajectories={})
    print('Exact ground', e0, e0/16, eigchecks, flush=True)
    trace = (HERE/'trajectory.jsonl').open('w')
    for dim, name in ((1, 'A_NN'), (2, 'B_NN_NNN')):
        m = Model(H, B, Q, diagonal, features, dim)
        starts = [np.full(dim, -.1), np.zeros(dim), np.full(dim, -.25)]
        optima = [optimize.minimize(m.var, x, jac=True, method='BFGS',
                                  options={'gtol':2e-11, 'maxiter':400}) for x in starts]
        opt = min(optima, key=lambda x:x.fun)
        rt = optimize.root(lambda x:m.var(x)[1], opt.x, tol=1e-11)
        star = rt.x if np.linalg.norm(rt.x-opt.x) < 1e-3 else opt.x
        ds = m.data(star)
        fopt = optimize.minimize(m.fn, star, jac=True, method='BFGS', options={'gtol':2e-10, 'maxiter':300})
        frt = optimize.root(lambda x:m.fn(x)[1], fopt.x, tol=1e-9)
        fnstar = frt.x if np.linalg.norm(frt.x-fopt.x) < 1e-3 else fopt.x
        df = m.data(fnstar)
        results['rows'] += [row(name,'var_opt',ds,e0),row(name,'fn_opt',df,e0)]
        results['optima'][name] = dict(var_starts=[dict(x=z.x, energy=z.fun, grad=z.jac, success=z.success) for z in optima],
                                       var_theta=star, fn_theta=fnstar,
                                       var_gradient=m.var(star)[1], fn_gradient=df['g'])
        eps = 2e-5
        vgfd, fgfd = [], []
        for j in range(dim):
            dt = np.eye(dim)[j]*eps
            vgfd.append((m.var(star+dt)[0]-m.var(star-dt)[0])/(2*eps))
            fgfd.append((m.fn(star+dt)[0]-m.fn(star-dt)[0])/(2*eps))
        c0t = m.target(ds,0.,'opt')
        c0theta, _, _ = m.fit(star,c0t['target'],multistart=True)
        # Deliberate bug: fit the relative target with uniform configuration weights.
        uniform_centered = m.F-m.F.mean(axis=0)
        broken_force = uniform_centered.T@c0t['w']/len(c0t['w'])
        broken_metric = uniform_centered.T@uniform_centered/len(c0t['w'])
        broken_step = np.linalg.solve(broken_metric,broken_force)
        results['checks'][name] = dict(HFN_psi_identity=ds['identity_error'],
                    var_gradient_fd=vgfd, var_gradient_exact=m.var(star)[1],
                    fn_gradient_fd=fgfd, fn_gradient_exact=ds['g'],
                    c0_correct_step=float(np.linalg.norm(c0theta-star)),
                    c0_correct_force=c0t['force'], broken_uniform_force=broken_force,
                    broken_uniform_step=broken_step, broken_must_fail=bool(np.linalg.norm(broken_step)>1e-4),
                    variance_at_star=float(ds['p']@((ds['el']-ds['e'])**2)))
        print(name,'var',star,ds['e']/16,ds['ef']/16,'fn',fnstar,df['e']/16,df['ef']/16,flush=True)
        for mode in ('opt','zero'):
            for c in (0., .5, 1., 1.3):
                ts = m.target(ds,c,mode)
                D, dtheta = ts['D'], ts['direction']
                G = ds['gu']/ds['p']
                gg = float(ds['p']@(G*G))
                dd = float(ds['p']@(D*D))
                ng = linalg.solve(ds['S'],ds['g'],assume_a='pos')
                pg = float(ds['g']@ng)
                pd = float(dtheta@ds['S']@dtheta)
                deriv = float(ds['g']@dtheta)
                derivative_fd = 0.
                if pd > 1e-20:
                    h = 2e-5/max(1.,np.linalg.norm(dtheta))
                    derivative_fd = (m.fn(star+h*dtheta)[0]-m.fn(star-h*dtheta)[0])/(2*h)
                stored, _, _ = m.fit(star,ts['target'],multistart=True)
                stored_data = m.data(stored)
                results['first_order'].append(dict(model=name, mode=mode,c=c,tau=ts['tau'],
                        theta_direction=dtheta, derivative=deriv, derivative_per_site=deriv/16,
                        derivative_fd=derivative_fd,
                        cos_function=float(ds['gu']@D/np.sqrt(gg*dd)) if gg*dd>1e-24 else None,
                        cos_tangent=deriv/np.sqrt(pg*pd) if pg*pd>1e-24 else None,
                        finite_stored_dEFN=(stored_data['ef']-ds['ef'])/16,
                        first_stored_theta=stored, target_e=ts['target_e']/16,
                        negative_mass=ts['negative_mass'],mean_w=ts['mean_w']))
                theta = star.copy()
                history = []
                status = 'max_rounds'
                for it in range(args.max_rounds+1):
                    d = m.data(theta)
                    target = m.target(d,c,mode)
                    new, fidelity, fit_grad = m.fit(theta,target['target'])
                    metric_step = float(np.sqrt(max(0,(new-theta)@d['S']@(new-theta))))
                    entry = dict(model=name,mode=mode,c=c,it=it,theta=theta,Evar=d['e'],EFN=d['ef'],
                                 tau=target['tau'],step=metric_step,force=target['force'],
                                 fidelity=fidelity,fit_grad=fit_grad,target_Evar=target['target_e'],
                                 negative_mass=target['negative_mass'],fn_residual=d['residual'])
                    history.append(entry)
                    trace.write(json.dumps(entry,default=serial)+'\n')
                    trace.flush()
                    if metric_step < 2e-9 and np.linalg.norm(target['force']) < 2e-8:
                        status = 'identity' if c==0 and mode=='zero' else 'converged'
                        break
                    if metric_step > 1e-6 and len(history)>5 and np.linalg.norm(new-np.asarray(history[-2]['theta']))<1e-9:
                        status='two_cycle';break
                    theta = new
                rises_var = sum(history[k+1]['Evar']>history[k]['Evar']+1e-10 for k in range(len(history)-1))
                rises_fn = sum(history[k+1]['EFN']>history[k]['EFN']+1e-10 for k in range(len(history)-1))
                results['rows'].append(row(name,f'{mode}_c{c:g}',d,e0,c=c,mode=mode,status=status,
                         rounds=it,metric_step=metric_step,force_norm=float(np.linalg.norm(target['force'])),
                         rises_var=rises_var,rises_fn=rises_fn,tau=target['tau']))
                results['trajectories'][f'{name}_{mode}_{c:g}'] = history
                print(name,mode,c,status,it,'evar',d['e']/16,'efn',d['ef']/16,
                      'rises',rises_var,rises_fn,'step',metric_step,flush=True)
                args.output.write_text(json.dumps(results,default=serial,indent=2)+'\n')
        results['checks'][name]['max_fn_eigen_residual']=m.max_residual
        results['checks'][name]['fn_solves']=m.n_fn
        assert results['checks'][name]['broken_must_fail']
        assert results['checks'][name]['c0_correct_step'] < 1e-7
        assert abs(np.sum(ds['gu'])) < 1e-10
    trace.close()
    results['elapsed_seconds']=time.time()-start
    results['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(results,default=serial,indent=2)+'\n')
    print('DONE',results['elapsed_seconds'],'seconds',flush=True)


if __name__ == '__main__':
    main()
