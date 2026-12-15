#!/usr/bin/env python3
"""Summarize exact/stochastic review evidence and run final algebraic controls.

Reuses quotable.check_series/plot_series for statistical gates and trace plots.
No simulations or nonlinear fits are repeated by this reporting entrypoint.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
sys.dont_write_bytecode=True
import argparse,csv,ctypes,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy
from scipy import linalg,stats
from growth_rule_check import System,orth,table,dump,HERE
from restricted_growth_check import Restricted,GrowthModel,DEFAULT
sys.path.insert(0,'/project/theorie/a/A.Otaifi/tools')
import quotable


def load_tsv(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))


def greedy(z,old,v,counts):
    z=z-old@(old.T@z);z=z/np.maximum(linalg.norm(z,axis=0),1e-100)
    rem=v.copy();initial=v@v;captured=0.;out=[]
    for k in range(1,min(max(counts),z.shape[1])+1):
        norm=np.sum(z*z,axis=0);score=np.where(norm>1e-16,(z.T@rem)**2/np.maximum(norm,1e-100),-1.)
        idx=int(np.argmax(score))
        if score[idx]<0:break
        q=z[:,idx]/np.sqrt(norm[idx]);c=q@rem;captured+=c*c;rem-=c*q
        z-=q[:,None]*(q@z)[None,:]
        if k in counts:out.append(dict(directions=k,captured_fraction=captured/initial))
    return out


def exact_tables(args):
    S=System(args.scratch);R=Restricted(S);t=np.load(args.scratch/'restricted_var_minimum.npz')['theta']
    blocks,arr=R.candidates(t);y,j,r,g,rp,gp,old,*_=arr
    rows=[]
    for target,v in [('variational',rp),('fixed_node',gp)]:
        for row in greedy(blocks['bond_pp'][0],old,v,[1,2,4,8,16,24,26,32,64]):
            rows.append(dict(lattice='4x4',guide='restricted_variational_minimum',target=target,**row))
    a=np.load(args.scratch/'rectangle_point.npz');b=np.load(args.scratch/'rectangle_fn.npz')
    old24=orth(np.column_stack([a['y'],a['jac']]))
    gp24=b['gradient']-old24@(old24.T@b['gradient'])
    for target,v in [('variational',a['rperp']),('fixed_node',gp24)]:
        for row in greedy(a['bond_seeds'],old24,v,[1,2,4,8,16,32,64,96]):
            rows.append(dict(lattice='4x6',guide='unoptimized_general_PP',target=target,**row))
    table(HERE/'bond_greedy_shares.tsv',rows)
    fits=load_tsv('restricted_candidate_fits.tsv');ranks=[]
    for family in ['jastrow','bond_pp','environment','bounded_variational']:
        a=[x for x in fits if x['family']==family and x['stage']=='1']
        sb=max(a,key=lambda x:float(x['score_share']));vb=max(a,key=lambda x:float(x['finite_var_gain_per_site']));fb=max(a,key=lambda x:float(x['finite_fn_gain_per_site']))
        ranks.append(dict(family=family,candidates=len(a),score_selected=sb['candidate'],finite_var_best=vb['candidate'],finite_fn_best=fb['candidate'],
                          selected_var_gain_per_site=sb['finite_var_gain_per_site'],best_var_gain_per_site=vb['finite_var_gain_per_site'],
                          rank_correlation=stats.spearmanr([float(x['score_share']) for x in a],[float(x['finite_var_gain_per_site']) for x in a]).correlation if len(a)>1 else 'not_applicable'))
    table(HERE/'selection_ranking.tsv',ranks)
    distance=[]
    for file in ['near_fixed_reference.json','distance_reference.json']:
        for x in json.loads((HERE/file).read_text()):
            distance.append({k:x[k] for k in ['guide','fn_state_distance','natural_exact_signal','natural_mixed2_signal','natural_mixed_sd','natural_per_sample_SNR','natural_mixed2_relative_bias','local_energy_mixed_variance','mixed_bad_bond_weight','min_abs_guide_orbit']})
    table(HERE/'directional_snr_distance.tsv',distance)
    table(HERE/'directional_reference.tsv',json.loads((HERE/'restricted_walker_reference.json').read_text()))


def stochastic_tables(args):
    ref=np.load(args.scratch/'walker_restricted_reference.npz')
    A=ref['A'];Ad=ref['Ad'];g=ref['exact'];natural=ref['natural'];names=[f'seed_{s}' for s in [1201,1302,1403,1504]]
    paths=[args.scratch/f'walker_long_restricted_M4096_seed{s}.npz' for s in [1201,1302,1403,1504]]
    hist=[np.load(p)['packet_hist'] for p in paths]
    gate=[];summary=[];curves=[]
    for i,lag in enumerate([0,25,100,400]):
        data=[h[:,i]@Ad*(2 if i==0 else 1) for h in hist]
        label='mixed2_direction' if lag==0 else f'forward_{lag}_direction'
        rc,lines=quotable.check_series(label,data,names=names);gate+=lines+['']
        mean,err,fails,info,res=quotable.series_core(names,data)
        gg=np.mean([h[:,i].mean(axis=0)@A for h in hist],axis=0)
        exact=float(g@natural)
        summary.append(dict(forward_steps=lag,vector_estimator='uncorrected_mixed' if lag==0 else 'pure_forward',
                            pooled_vector_cosine=float(gg@g/(linalg.norm(gg)*linalg.norm(g))),pooled_vector_relative_error=linalg.norm(gg-g)/linalg.norm(g),
                            directional_estimator='twice_mixed' if lag==0 else 'pure_forward',directional_mean=mean,directional_error=err,directional_exact=exact,
                            statistical_gate='QUOTABLE' if rc==0 else 'NOT_QUOTABLE',total_walker_generations=4*853528576,
                            root_observations=4*4096*512))
        if lag in [0,400]:
            quotable.plot_series(SimpleNamespace(files=names,name=label,plot=str(HERE/f'{label}_traces.png')),data,res)
        for n in [16,64,256,512]:
            estimate=np.mean([h[:n,i].mean(axis=0)@A for h in hist],axis=0)
            curves.append(dict(blocks_per_seed=n,forward_steps=lag,pooled_vector_cosine=estimate@g/(linalg.norm(estimate)*linalg.norm(g)),
                               pooled_vector_relative_error=linalg.norm(estimate-g)/linalg.norm(g),
                               total_walker_generations=4*4096*(int(np.ceil(20/.0055857634937686714))+400*n)))
    (HERE/'statistics_gate.txt').write_text('\n'.join(gate))
    table(HERE/'stochastic_gradient_summary.tsv',summary);table(HERE/'stochastic_convergence.tsv',curves)


def checks(args):
    S=System(args.scratch);R=Restricted(S);t=np.load(args.scratch/'restricted_var_minimum.npz')['theta']
    rng=np.random.default_rng(413);checks={}
    # Restricted analytic derivative: independent finite differences.
    y,j=R.evaluate(t);v=rng.normal(size=4);v/=linalg.norm(v);h=1e-5
    fd=(R.evaluate(t+h*v,jac=False)-R.evaluate(t-h*v,jac=False))/(2*h)
    checks['restricted_derivative_error']=linalg.norm(fd-j@v)
    # A finite, rank-two pairing change has exactly quadratic determinant
    # dependence. Check both raw polynomial and Hessian residual expressions.
    for label,f in [('restricted',R.matrix(t)),('general',S.f0)]:
        perm=np.arange(16);perm[0],perm[1]=perm[1],perm[0];delta=f[perm][:,perm]-f
        p0=S.pair(f);plus=S.pair(f+delta);minus=S.pair(f-delta);second=plus+minus-2*p0;first=(plus-minus)/2
        q=.371;pred=p0+q*first+q*q*second/2;actual=S.pair(f+q*delta)
        checks[label+'_rank2_quadratic_relative_error']=linalg.norm(actual-pred)/max(linalg.norm(actual),1e-30)
        checks[label+'_broken_no_hessian_relative_error']=linalg.norm(actual-p0-q*first)/max(linalg.norm(actual),1e-30)
    # The natural metric and near-node endpoint are recorded explicitly.
    ref=np.load(args.scratch/'walker_restricted_reference.npz');dd=ref['natural'];checks['natural_direction_norm']=linalg.norm(j@dd)
    end=np.load(args.scratch/'restricted_fn_endpoint.npz');fn=S.fn(end['y'])
    checks['fn_endpoint_eigen_residual']=fn['residual'];checks['fn_endpoint_identity_residual']=fn['identity'];checks['fn_endpoint_min_abs']=min(abs(end['y']))
    # Two-state stochastic transition/branching unit control, analytic one-step
    # law versus 200000 actual random walkers. A no-branching mutation differs.
    import walker_gradient_check as wc
    src=HERE/'gfmc_kernel.cpp';so=args.scratch/('gfmc_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    lib=ctypes.CDLL(str(so));wc.KERNEL=lib.gfmc_evolve;wc.KERNEL.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_uint64];wc.KERNEL.restype=None
    M=np.array([[0.,-.7],[-.7,1.3]]);ev=linalg.eigvalsh(M)[0];guide=np.array([1.,.2]);G=np.eye(2)-.3*(M-ev*np.eye(2));K=G.T*guide[None,:]/guide[:,None]
    branch=K.sum(axis=1);cdf=np.cumsum(K/branch[:,None],axis=1);cdf[:,-1]=1.
    walkers=np.r_[np.zeros(100000,dtype=np.int64),np.ones(100000,dtype=np.int64)]
    moved,_=wc.evolve(walkers,np.arange(len(walkers)),cdf,branch,1,91335)
    actual=np.bincount(moved,minlength=2)/len(moved);expected=np.array([.5,.5])@K;expected/=expected.sum()
    broken=np.array([.5,.5])@(K/branch[:,None])
    checks['two_state_branching_frequency_error']=max(abs(actual-expected));checks['two_state_no_branching_mutation_error']=max(abs(broken-expected))
    checks['validation_pass']=bool(checks['restricted_derivative_error']<1e-7 and checks['restricted_rank2_quadratic_relative_error']<1e-12 and checks['general_rank2_quadratic_relative_error']<1e-12 and checks['two_state_branching_frequency_error']<.005 and checks['two_state_no_branching_mutation_error']>.01)
    dump(HERE/'addendum_verification.json',checks);print(checks)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scratch',type=Path,default=DEFAULT)
    p.add_argument('--phase',choices=['all','checks','manifest'],default='all');args=p.parse_args()
    if args.phase=='all':exact_tables(args);stochastic_tables(args)
    if args.phase in ['all','checks']:checks(args)
    entries={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir() if p.is_file() and p.suffix in ['.py','.cpp','.tsv','.json','.md'] and p.name!='manifest.json'}
    deps=[HERE.parent/'astra_saturation_20261215'/'saturation_check.py',HERE.parent/'astra_loop_principle_20261214'/'exact_check.py',Path('/project/theorie/a/A.Otaifi/tools/quotable.py')]
    dump(HERE/'manifest.json',dict(scratch=str(args.scratch),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                                   dependencies={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in deps},files=entries))


if __name__=='__main__':main()
