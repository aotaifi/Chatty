#!/usr/bin/env python3
"""Independent controls for followup_check, with complete deterministic output."""
import sys
sys.dont_write_bytecode=True
from followup_check import *
from scipy.sparse.csgraph import connected_components


def bond_estimate(d,rho):
    q=d['a']**2*rho**2
    z=q.sum()
    Q=sparse.triu(d['Q'],k=1).tocoo()
    x,y=Q.row,Q.col
    weights=Q.data*d['a'][x]*d['a'][y]*(rho[x]**2-rho[y]**2)/z
    return weights@(d['O'][y]-d['O'][x])


def boundary_checks(args):
    ref=json.loads(args.input.read_text())
    cache=DEFAULT_CACHE/'followup'/'verification'
    H,B,Q,diagonal,F=build_lattice(cache)
    states=np.load(cache/'lattice.npz')['states']
    FC,P,disps=features(states)
    m=ExtendedModel(H,B,Q,diagonal,FC)
    out={}
    for method in ('J_var_1','J_var_1.3'):
        row=ref['classes']['C']['descents'][method]
        theta=np.array(row['theta'])
        a,O,_=m.signed_state(theta);p=a*a
        e=float(a@(H@a));K=(B@a)/a;V=(Q@a)/a
        Fc=O-p@O;S=Fc.T@(p[:,None]*Fc)
        denom=diagonal+V-e
        d=dict(a=a,O=O,Q=Q,V=V)
        g=estimate(d,(K/denom)**float(method.split('_')[-1]))
        v=-metric(S)[0]@g
        v/=np.linalg.norm(v)
        trials=[]
        for step in (0.,1e-6,1e-5,1e-4,1e-3):
            at=m.amplitude(theta+step*v);et=float(at@(H@at))
            dt=diagonal+(Q@at)/at-et
            trials.append(dict(step=step,Evar=et,denom_min=float(dt.min()),nonpositive_count=int(np.sum(dt<=0))))
        out[method]=dict(theta=theta,direction=v,trials=trials)
    args.output.write_text(json.dumps(out,default=serial,indent=2)+'\n')
    print(json.dumps(out,default=serial,indent=2))


def force_root_check(args):
    # Characterization only: never substitute this root for a descent endpoint.
    import followup_check as compute
    ref=json.loads(args.input.read_text())
    cache=DEFAULT_CACHE/'followup'/'verification'
    H,B,Q,diagonal,F=build_lattice(cache)
    states=np.load(cache/'lattice.npz')['states'];FC,P,disps=features(states)
    sym=SymmetrySolver(states);compute.eigsh=sym;original.eigsh=sym
    m=ExtendedModel(H,B,Q,diagonal,FC,P)
    method='J_FN_0.5'
    theta=np.array(ref['classes']['D']['descents'][method]['theta'])
    def fun(t):
        return evaluate(m,t,method)[1]['gradient']
    try:
        r=optimize.root(fun,theta,method='hybr',options={'xtol':1e-8,'maxfev':300})
        _,d,_=evaluate(m,r.x,method)
        out=dict(success=bool(r.success),message=str(r.message),function_evaluations=r.nfev,start=theta,root=d,
                 displacement=float(np.linalg.norm(r.x-theta)),note='Diagnostic root only; not a descent result')
    except Exception as e:out=dict(failure=str(e),start=theta)
    args.output.write_text(json.dumps(out,default=serial,indent=2)+'\n')
    print(json.dumps(out,default=serial,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=HERE/'followup_full.json')
    parser.add_argument('--output',type=Path,default=HERE/'followup_verification.json')
    parser.add_argument('--phase',choices=['controls','boundaries','root'],default='controls')
    args=parser.parse_args()
    if args.phase=='boundaries':
        boundary_checks(args);return
    if args.phase=='root':
        force_root_check(args);return
    ref=json.loads(args.input.read_text())
    cache=DEFAULT_CACHE/'followup'/'verification';cache.mkdir(parents=True,exist_ok=True)
    H,B,Q,diagonal,F=build_lattice(cache)
    states=np.load(cache/'lattice.npz')['states']
    FC,P,disps=features(states)
    sym=SymmetrySolver(states)
    out=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input=str(args.input),
             solver_dimension=sym.P.shape[1],classes={})
    for name,c in ref['classes'].items():
        m=ExtendedModel(H,B,Q,diagonal,F[:,:1] if name=='A' else F if name=='B' else FC,P if name=='D' else None)
        checks=[]
        for label,theta in [('star',c['star']),('fnstar',c['fnstar'])]+[(p,c['points'][p]['theta']) for p in ('half','high')]:
            theta=np.array(theta)
            d=m.data(theta)
            M=sparse.diags(diagonal+d['V'])-d['B']
            vals,vec=sym(M,k=1,which='SA',v0=d['a'],tol=2e-13,maxiter=10000)
            gres=float(np.linalg.norm(M@vec[:,0]-vals[0]*vec[:,0]))
            # Five-point finite differences use independent full-space eigsh.
            h=7e-5
            fd=[]
            for j in range(m.dim):
                t=np.eye(m.dim)[j]*h
                fd.append((m.fn(theta-2*t)[0]-8*m.fn(theta-t)[0]+8*m.fn(theta+t)[0]-m.fn(theta+2*t)[0])/(12*h))
            errors=[]
            for method in METHODS:
                try:
                    rho,_=ratio(m,d,method)
                    errors.append(float(np.max(np.abs(bond_estimate(d,rho)-estimate(d,rho)))))
                except FloatingPointError:pass
            checks.append(dict(point=label,full_residual=d['residual'],reduced_residual=gres,
                symmetry_energy_error=float(abs(vals[0]-d['ef'])),
                independent_bond_error=max(errors),fd=fd,hf=d['g'],fd_error=float(np.max(np.abs(np.array(fd)-d['g']))),
                known_error=float(np.max(np.abs(estimate(d,d['b']/d['a'])-d['g']))),
                constant_max=float(np.max(np.abs(estimate(d,np.ones(len(states)))))),
                kept_components=connected_components(d['B'],directed=False,return_labels=False)))
        ds=m.data(c['star']); inv,_=metric(ds['S'])
        long=[]
        for steps in (10,11,20,21,50,51,100,101,300,301):
            _,row,_=evaluate(m,np.array(c['star']),f'sweep_{steps}',ds)
            row['relative_gradient_error']=float(np.sqrt(max(0,(row['gradient']-ds['g'])@inv@(row['gradient']-ds['g'])))/row['true_norm'])
            long.append(row)
        # Kept NN moves reverse the parity of the number of up spins on A.
        sublattice=[x+4*y for x in range(4) for y in range(4) if (x+y)%2==0]
        parity=(-1.)**sum((states>>i)&1 for i in sublattice)
        denom=ds['K']+ds['el']-ds['ef']
        phi=ds['b'];partner=parity*phi
        periodic_residual=float(np.linalg.norm(ds['B']@partner/denom+partner))
        cl=dict(points=checks,long_sweeps=long,jacobi_minus_one_residual=periodic_residual)
        if name in ('C','D'):
            null=np.array([float((dx+dy)%2) for dx,dy in disps]+([0.] if name=='D' else []))
            v=ds['O']@null;sf=ds['Q'].tocoo()
            cl['FN_null_direction']=null
            cl['max_sf_null_difference']=float(np.max(np.abs(v[sf.row]-v[sf.col])))
        if name=='D':
            theta=np.array(c['star']);theta[-1]=.9
            d=m.data(theta)
            rows=[]
            for method in METHODS:
                try:rows.append(evaluate(m,theta,method,d)[1])
                except FloatingPointError as e:rows.append(dict(method=method,status='invalid',reason=str(e)))
            cl['signed_point']=dict(theta=theta,Evar=d['e'],EFN=d['ef'],negative_count=int(np.sum(d['sign']<0)),
                                    rows=rows,residual=d['residual'],kept_components=connected_components(d['B'],directed=False,return_labels=False))
            h=7e-5;t=np.eye(m.dim)[-1]*h
            fd=(m.fn(theta-2*t)[0]-8*m.fn(theta-t)[0]+8*m.fn(theta+t)[0]-m.fn(theta+2*t)[0])/(12*h)
            cl['signed_point']['alpha_fd_error']=float(abs(fd-d['g'][-1]))
            cl['signed_point']['exact_error']=float(np.max(np.abs(estimate(d,d['b']/d['a'])-d['g'])))
        out['classes'][name]=cl
        args.output.write_text(json.dumps(out,default=serial,indent=2)+'\n')
        print(name,'fd',max(x['fd_error'] for x in checks),'bond',max(x['independent_bond_error'] for x in checks),'sym',max(x['symmetry_energy_error'] for x in checks),flush=True)
    assert max(x['fd_error'] for c in out['classes'].values() for x in c['points'])<2e-7
    assert max(x['independent_bond_error'] for c in out['classes'].values() for x in c['points'])<2e-10
    assert max(x['symmetry_energy_error'] for c in out['classes'].values() for x in c['points'])<2e-10
    assert all(c['jacobi_minus_one_residual']<1e-9 for c in out['classes'].values())
    out['verdict']='PASS'
    args.output.write_text(json.dumps(out,default=serial,indent=2)+'\n')
    print('PASS: independent full-space, finite-difference, bond and periodic-Jacobi controls',flush=True)


if __name__=='__main__':main()
