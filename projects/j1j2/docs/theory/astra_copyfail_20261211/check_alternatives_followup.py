"""Exact follow-up to items 57/59/60, all outputs in this directory."""
import sys
sys.dont_write_bytecode=True
import json, itertools
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply

P=Path('/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2')
sys.path.insert(0,str(P/'docs/theory/review_items46_47_scripts'))
from common import Model,bonds_square
m=Model(16,bonds_square(4,.5)); H=m.H; n=H.shape[0]
rng=np.random.default_rng(20261211)
bits=(m.states[:,None]>>np.arange(16))&1
spins=2*bits-1
s=(-1.)**bits[:,[i for i in range(16) if (i//4+i%4)%2==0]].sum(axis=1)
corr=sum(spins[:,i]*spins[:,j] for i,j,J in m.bonds if J==1)
a=np.exp(-.08*corr+.03*rng.normal(size=n)); a/=np.linalg.norm(a)
A=sp.diags(s)@H@sp.diags(s)
C=A.tocoo(); off=C.row!=C.col
bad=off&(C.data>0); r,c,h=C.row[bad],C.col[bad],C.data[bad]
good=off&(C.data<0)
K=sp.csr_matrix((C.data[good],(C.row[good],C.col[good])),shape=(n,n))
def fn(a0):
    return K+sp.diags(H.diagonal()+np.bincount(r,weights=h*a0[c]/a0[r],minlength=n))
def grd(F,a0):
    e,u=eigsh(F,k=1,which='SA',v0=a0,tol=1e-11)
    u=u[:,0]; u*=np.sign(u@a0)
    return float(e[0]),u
def force(a0,u):
    rho=u/a0
    return np.bincount(r,weights=h*a0[c]*(rho[c]**2-rho[r]**2),minlength=n)
F=fn(a); ef,u=grd(F,a)
EL=A@a/a
D=np.bincount(r,weights=h*a[c]*(EL[r]-EL[c]),minlength=n)
gf=force(a,u)
short=[]
for tau in [1e-2,1e-3,1e-4]:
    ut=expm_multiply(-tau*(F-sp.eye(n)*float(a@(A@a))),a)
    ut/=np.linalg.norm(ut)
    gt=force(a,ut)
    short.append({'tau':tau,'short_force_over_2tau_relative_error_to_D':float(np.linalg.norm(gt/(2*tau)-D)/np.linalg.norm(D)),
                  'true_ground_force_relative_error_of_2tauD':float(np.linalg.norm(gf-2*tau*D)/np.linalg.norm(gf))})

# Exact, globally certified positive-sign cone optimum on the physical 4x4 H:
# all off-diagonals positive, so minimum over a>=0 is min(diag H).
plus=np.ones(n)/np.sqrt(n); i=int(np.argmin(H.diagonal()))
posH=H.tocoo(); offp=posH.row!=posH.col
pr,pc,pv=posH.row[offp],posH.col[offp],posH.data[offp]
def plus_fn_energy(a0):
    return float(np.min(H.diagonal()+np.bincount(pr,weights=pv*a0[pc]/a0[pr],minlength=n)))
seq=[]
for eps in [1e-2,1e-4,1e-6]:
    av=np.full(n,eps); av[i]=1
    seq.append({'epsilon':eps,'EFN':plus_fn_energy(av),'Evar':float(av@(H@av)/(av@av))})

# Irreducible 3-state example: unique FN ground state at the interior fixed point,
# but two lower-energy boundary minima. No degeneracy loophole in the FN solve.
B=np.array([[-1/6,5/6,-2/3],[5/6,-1/6,-2/3],[-2/3,-2/3,4/3]])
def small_fn(b):
    off=B.copy(); np.fill_diagonal(off,0); blocked=np.maximum(off,0)
    return np.minimum(off,0)+np.diag(np.diag(B)+(blocked@b)/b)
b=np.ones(3)/np.sqrt(3)
wf,uf=np.linalg.eigh(small_fn(b)); vf=uf[:,0]*np.sign(uf[:,0]@b)
candidates=[]
for size in [1,2,3]:
    for J0 in itertools.combinations(range(3),size):
        J=list(J0); w,v=np.linalg.eigh(B[np.ix_(J,J)])
        for k in range(size):
            vec=v[:,k]; vec*=np.sign(vec.sum())
            if np.min(vec)<=1e-12: continue
            full=np.zeros(3); full[J]=vec
            absent=[j for j in range(3) if j not in J]
            if absent and np.min((B@full)[absent]) < -1e-10: continue
            candidates.append((float(w[k]),full.tolist()))
emin=min(x[0] for x in candidates)
boundary=np.array(min(candidates,key=lambda x:x[0])[1])
approach=[float(np.linalg.eigvalsh(small_fn(boundary+eps))[0]) for eps in [1e-3,1e-5,1e-7]]

# Check that the exact ground-state force is not universally aligned with D.
# This is a general finite-matrix counterexample search, not J1-J2 production.
rg=np.random.default_rng(9241); counter=None
for k in range(10000):
    X=rg.normal(size=(4,4)); X=(X+X.T)/2
    aa=np.exp(.6*rg.normal(size=4)); aa/=np.linalg.norm(aa)
    oo=X.copy(); np.fill_diagonal(oo,0); bb=np.maximum(oo,0)
    FF=np.minimum(oo,0)+np.diag(np.diag(X)+(bb@aa)/aa)
    ee,uu=np.linalg.eigh(FF); vv=uu[:,0]*np.sign(uu[:,0]@aa)
    if vv.min()<1e-7 or ee[1]-ee[0]<1e-7: continue
    delta=FF-X; dd=delta@(X@aa); rho=vv/aa
    gg=bb@(aa*rho**2)-rho**2*(bb@aa)
    dot=float(gg@dd)
    if dot < -1e-5:
        eps=1e-5; anew=aa*np.exp(-eps*dd/aa)
        Fnew=np.minimum(oo,0)+np.diag(np.diag(X)+(bb@anew)/anew)
        counter={'trial':k,'H':X.tolist(),'guide':aa.tolist(),'g_dot_D':dot,
                 'cosine':dot/(np.linalg.norm(gg)*np.linalg.norm(dd)),
                 'EFN_old':float(ee[0]),'EFN_after_negative_D_log_step':float(np.linalg.eigvalsh(Fnew)[0]),
                 'eta':eps,'FN_gap':float(ee[1]-ee[0]),'FN_min_amplitude':float(vv.min())}
        break

# Reconstruct exactly the requested stored-row measure; distinguish RMS from sigma.
R=Path('/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor')
sub=np.load(R/'inputs/sub450k.npz'); ix=sub['idx']; zz=np.load(R/'pool/weights.npz')
ho=zz['ho'][ix].astype(bool)
c1=np.load(R/'fit_r1/targets/c1.npy',mmap_mode='r')[ix]
lnrel=np.load(R/'round2/targets/lnpsi_rel.npy')
elb=np.load(R/'fit_r1/targets/EL.npy'); elc=np.load(R/'round2/targets/EL.npy')
const=json.loads((R/'round2/moments/consts_r2.json').read_text()); al=const['alpha']; shift=const['E']
moments={}
for tag,mask,key in [('train',~ho,'Wtr'),('heldout',ho,'Who')]:
    ww=zz[key][ix].astype(float)/np.exp(c1)/sub['p']
    ww*=np.exp(2*(lnrel-lnrel.max())); ww=ww[mask]; ww/=ww.sum()
    xb=elb[mask]; xc=elc[mask]
    mb=float(ww@xb); mc=float(ww@xc)
    sb=float(np.sqrt(ww@(xb-mb)**2)); sc=float(np.sqrt(ww@(xc-mc)**2))
    rb=float(np.sqrt(ww@(xb-shift)**2)); rc=float(np.sqrt(ww@(xc-shift)**2))
    aa=al*(xc-shift); pp=al*(xb-shift); vv=aa-pp
    # Each part has exactly 10.6% relative error, strongly correlated between parts.
    err=.106*pp+.106*vv
    moments[tag]={'mean_base':mb,'mean_current':mc,'E_shift':shift,
       'sigma_base_under_current_measure':sb,'sigma_current':sc,
       'rms_base_about_shift':rb,'rms_current_about_shift':rc,
       'RMS_cancellation_factor':rb/rc,'sigma_ratio':sb/sc,
       'full_two_part_condition_number':float((np.sqrt(ww@pp**2)+np.sqrt(ww@vv**2))/np.sqrt(ww@aa**2)),
       'correlated_10p6percent_part_errors_relative_total_error':float(np.sqrt(ww@err**2)/np.sqrt(ww@aa**2))}

record=json.loads(Path('/project/theorie/a/A.Otaifi/runs/j1j2/symK_6x6/symK_A.json').read_text())
width=27-record['E0_total']
sign_bounds={}
for tag,wkey,ekey in [('A','w_s_psi_vs_exact','E_FN_psi_dE_site'),
                     ('P_A','w_s_Ppsi_vs_exact','E_FN_Ppsi_dE_site_thisspace')]:
    eps=record[wkey]; gap=record[ekey]
    sign_bounds[tag]={'wrong_sign_exact_GS_Born_weight':eps,'initial_FN_gap_per_site':gap,
       'spectral_width_total':width,'upper_bound_sign_cone_gap_per_site':width*eps/36,
       'lower_bound_removable_fraction':1-width*eps/(36*gap),
       'h_W_threshold_for_60percent_removal_total':record['E0_total']+.4*36*gap*(1-eps)/eps}

eg,vg=eigsh(H,k=2,which='SA',v0=s*a,tol=1e-12)
order=np.argsort(eg); eg=eg[order]; gs=vg[:,order[0]]
wrong=np.argsort(gs**2)[n//2:n//2+21]
vwrong=np.zeros(n); vwrong[wrong]=gs[wrong]
mass=float(vwrong@vwrong); truncated=gs-vwrong
e_trunc=float(truncated@(H@truncated)/(truncated@truncated))
hw=float(vwrong@(H@vwrong)/mass)
bound_check={'wrong_GS_mass':mass,'trial_gap':e_trunc-float(eg[0]),
 'cut_formula':mass*(hw-float(eg[0]))/(1-mass),
 'spectral_upper_bound':(12-float(eg[0]))*mass,
 'spectral_lower_bound_on_cone_gap':float(eg[1]-eg[0])*mass}
assert abs(bound_check['trial_gap']-bound_check['cut_formula'])<1e-11
assert bound_check['trial_gap']<=bound_check['spectral_upper_bound']+1e-11

out={'short_projection_4x4':short,
 'physical_4x4_positive_sign_sector':{'cone_optimum':float(H.diagonal().min()),
    'uniform_eigenvalue':float(plus@(H@plus)),
    'uniform_eigen_residual':float(np.linalg.norm(H@plus-12*plus)),
    'number_minimum_diagonal_rows':int(np.sum(H.diagonal()==H.diagonal().min())),
    'positive_approach_to_cone_optimum':seq},
 'irreducible_three_state_counterexample':{'H':B.tolist(),'FN_spectrum_at_uniform':wf.tolist(),
    'self_consistency_error':float(np.linalg.norm(vf-b)), 'all_Pareto_candidates':candidates,
    'global_cone_optimum':emin,'boundary_FN_approach':approach},
 'wrong_direction_counterexample':counter,'stored_59a_moments':moments,
 'six_by_six_sign_cone_bounds':sign_bounds,'sign_cone_bound_check_4x4':bound_check}
assert max(np.linalg.norm((F-A)@a),np.linalg.norm((F-A)@(A@a)-D))<1e-10
assert short[-1]['short_force_over_2tau_relative_error_to_D']<short[0]['short_force_over_2tau_relative_error_to_D']/50
assert short[-1]['true_ground_force_relative_error_of_2tauD']>.99
assert np.linalg.norm(vf-b)<1e-10 and emin<-.4
assert abs(approach[-1]-emin)<1e-6
assert counter is not None and counter['EFN_after_negative_D_log_step']>counter['EFN_old']
Path(__file__).with_name('alternatives_followup_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
