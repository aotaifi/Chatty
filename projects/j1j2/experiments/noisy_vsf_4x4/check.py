"""Exact 4x4 J1-J2 (J2/J1=0.5, PBC, Sz=0) check of the noisy sign-flip-potential idea.
Self-contained Hamiltonian. Output: runs/j1j2/noisy_vsf_4x4/result.json"""
import os
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_k,"1")
import json, itertools, math, signal, traceback, sys, time
def _h(sig,fr):
    sys.stderr.write('SIGTERM at t=%.0f\n'%(time.time()-T0)); traceback.print_stack(fr); sys.stderr.flush(); sys.exit(143)
T0=time.time(); signal.signal(signal.SIGTERM,_h)
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize_scalar

L=4; N=16; J2=0.5
OUT="/project/theorie/a/A.Otaifi/runs/j1j2/noisy_vsf_4x4/result.json"

def build(J2):
    states=np.array([s for s in range(1<<N) if bin(s).count("1")==N//2],dtype=np.int64)
    idx=-np.ones(1<<N,dtype=np.int64); idx[states]=np.arange(len(states))
    site=lambda x,y:(x%L)+L*(y%L)
    bonds=[]
    for x in range(L):
        for y in range(L):
            i=site(x,y)
            bonds+= [(i,site(x+1,y),1.0),(i,site(x,y+1),1.0),(i,site(x+1,y+1),J2),(i,site(x+1,y-1),J2)]
    assert len(set((min(a,b),max(a,b),w) for a,b,w in bonds))==64
    n=len(states); diag=np.zeros(n); R=[];C=[];V=[]
    ar=np.arange(n)
    for a,b,w in bonds:
        ba=(states>>a)&1; bb=(states>>b)&1
        diag+=w*0.25*np.where(ba==bb,1.0,-1.0)
        m=ba!=bb
        t=states[m]^((1<<a)|(1<<b))
        R.append(ar[m]); C.append(idx[t]); V.append(np.full(m.sum(),0.5*w))
    Hoff=sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(n,n))
    Hoff.sum_duplicates()
    H=(Hoff+sp.diags(diag)).tocsr()
    nA=np.zeros(n,dtype=int)
    for x in range(L):
        for y in range(L):
            if (x+y)%2==0: nA+=(states>>site(x,y))&1
    return H,diag,Hoff.tocsr(),np.where(nA%2==0,1.0,-1.0)

def lowest(M):
    w,v=eigsh(M,k=1,which="SA",tol=1e-13)
    return float(w[0]),v[:,0]

H,hd,Hoff,SM=build(J2)
n=H.shape[0]; assert n==12870
assert abs(H-H.T).max()<1e-14
E0,psi=lowest(H)
# independent checks: full dense for J2=0 Heisenberg 4x4 known E/N=-0.7017802 ; J2=0.5 project value -0.52862 (docs) and J2=0 value -0.70178 (literature)
H0,_,_,_=build(0.0); E00,_=lowest(H0)
print("E0/N J2=0.5:",E0/N," J2=0:",E00/N)
assert abs(E00/N+0.70178)<2e-5, "J2=0 4x4 Heisenberg energy wrong"
assert abs(E0/N+0.528620)<2e-6, "J2=0.5 4x4 energy unexpected"

Hc=Hoff.tocoo(); R=Hc.row; C=Hc.col; Hv=Hc.data
order=np.lexsort((C,R)); R=R[order];C=C[order];Hv=Hv[order]
ptr=np.searchsorted(R,np.arange(n+1))
assert np.all(np.diff(ptr)>0)

def fn_matrix(S,rfun):
    """sign-free FN matrix: diag = H_xx + V_sf, kept offdiag = s_xy=S_x H_xy S_y (<0).
    rfun(R,C)-> r_xy for all stored entries."""
    s=S[R]*Hv*S[C]
    viol=s>0
    r=rfun(R,C)
    Vsf=np.bincount(R[viol],weights=(np.abs(Hv)*r)[viol],minlength=n)
    keep=~viol
    M=sp.csr_matrix((s[keep],(R[keep],C[keep])),shape=(n,n))+sp.diags(hd+Vsf)
    return M.tocsr(),Vsf,viol
def EFN_amp(S,A):
    M,_,_=fn_matrix(S,lambda r,c:A[c]/A[r]); return lowest(M)[0],M
def EFN_rmat(S,rvals):  # rvals aligned with stored entries
    M,Vsf,viol=fn_matrix(S,lambda r,c:rvals); return lowest(M)[0],viol

# ---- step 1 known case
Sg=np.where(psi>=0,1.0,-1.0); Ag=np.abs(psi)
print("min |psi|:",Ag.min()); assert Ag.min()>1e-12
E1,_=EFN_amp(Sg,Ag); known=E1-E0
print("known case E_FN-E0 =",known); assert abs(known)<1e-10
# broken version: a wrong amplitude must NOT give E0
Ebr,_=EFN_amp(Sg,Ag**0.5); print("broken (amp=|psi|^.5, exact sign) E_FN-E0 per site",(Ebr-E0)/N); assert Ebr-E0>1e-3

# ---- step 2
S=SM.copy(); A0=Ag**0.5
Efn0,M0=EFN_amp(S,A0)
print("E_FN[S,A0]-E0 per site:",(Efn0-E0)/N)
Efn_exact_amp=EFN_amp(S,Ag)[0]
sgn=S[R]*Hv*S[C]
print("marshall violating pairs fraction:",float((sgn>0).mean()),"E_FN[S_M,|psi|]-E0 per site",(Efn_exact_amp-E0)/N)

# ---- step 3
Hd_FN=M0.diagonal()
lam_min=Hd_FN.max()
Kmask=sgn<0  # kept entries
# form 1 terms
def form1_terms(Lam):
    D=(Lam-Hd_FN)*A0
    T=-sgn*A0[C]*Kmask      # only kept entries; others excluded below
    return D,T
def A1_form1(Lam):
    D=(Lam-Hd_FN)*A0
    off=np.bincount(R[Kmask],weights=(-sgn*A0[C])[Kmask],minlength=n)
    return D+off
def E_of_A(Asigned):
    return EFN_amp(S,np.abs(Asigned))[0]
f1=lambda Lam:E_of_A(A1_form1(Lam))
grid=lam_min+np.concatenate([np.linspace(-60,0,121,endpoint=False),np.logspace(-2,2.5,120)])
vals=np.array([f1(l) for l in grid]); ib=int(np.argmin(vals))
lo=min(grid[max(ib-1,0)],grid[min(ib+1,len(grid)-1)]); hi=max(grid[max(ib-1,0)],grid[min(ib+1,len(grid)-1)])
rs=minimize_scalar(f1,bounds=(lo,hi),method="bounded",options={"xatol":1e-9})
Lbest=rs.x if rs.fun<vals[ib] else grid[ib]; E_A1_f1=min(rs.fun,vals[ib])
print("form1: best Lambda",Lbest,"(lam_min=%.4f)"%lam_min,"E_FN-E0 /site",(E_A1_f1-E0)/N,"edge?",ib in (0,len(grid)-1))
A1s_f1=A1_form1(Lbest)
# form 2 Lanczos
Ev=float(np.sum(A0**2*(H@(S*A0))/(S*A0))/np.sum(A0**2))
EL=(H@(S*A0))/(S*A0)
def A1_form2(al):
    return A0*(1+al*(EL-Ev))
f2=lambda al:E_of_A(A1_form2(al))
agrid=-np.concatenate([np.logspace(-3.5,0.5,200)])
v2=np.array([f2(a) for a in agrid]); i2=int(np.argmin(v2))
rs2=minimize_scalar(f2,bounds=tuple(sorted((agrid[max(i2-1,0)],agrid[min(i2+1,len(agrid)-1)]))),method="bounded",options={"xatol":1e-10})
abest=rs2.x if rs2.fun<v2[i2] else agrid[i2]; E_A1_f2=min(rs2.fun,v2[i2])
# check positive alpha too
vp=[f2(a) for a in np.logspace(-3,0,20)]
print("form2: best alpha",abest,"E_FN-E0 /site",(E_A1_f2-E0)/N,"edge?",i2 in (0,len(agrid)-1),"best positive alpha E-E0/site",(min(vp)-E0)/N)
A1s_f2=A1_form2(abest)
# off-diagonal terms for form 2: all stored entries, t = alpha*sgn*A0[y]; diag D=A0(1+al(Hxx-Ev))
def terms_form1():
    D=(Lbest-Hd_FN)*A0
    tm=np.where(Kmask,-sgn*A0[C],np.nan)
    return D,tm,Kmask
def terms_form2():
    D=A0*(1+abest*(hd-Ev))
    tm=abest*sgn*A0[C]
    return D,tm,np.ones_like(Kmask)
FORMS={"lambda_form":(terms_form1,A1s_f1,E_A1_f1),"lanczos_form":(terms_form2,A1s_f2,E_A1_f2)}
for k,(tf,As,Ex) in FORMS.items():
    D,tm,mk=tf(); chk=D+np.bincount(R[mk],weights=tm[mk],minlength=n)
    assert np.allclose(chk,As,atol=1e-12)
print("rows where exact signed A1 <=0: f1",int((A1s_f1<=0).sum()),"f2",int((A1s_f2<=0).sum()))

gain_den={}
combos_cache={}
def combos(nn,m):
    key=(nn,m)
    if key not in combos_cache: combos_cache[key]=np.array(list(itertools.combinations(range(nn),m)),dtype=np.int64)
    return combos_cache[key]

def mvals(nn): return {"all":nn,"n/2":max(1,math.ceil(nn/2)),"n/4":max(1,math.ceil(nn/4)),"n/8":max(1,math.ceil(nn/8)),"1":1}
NDRAW=8000
MN=["all","n/2","n/4","n/8","1"]

res={"E0":E0,"E0_per_site":E0/N,"E0_J2_0_per_site":E00/N,"dim":n,
     "step1_known_case_EFN_minus_E0":known,
     "step2_EFN_A0_minus_E0_per_site":(Efn0-E0)/N,
     "EFN_marshall_exact_amp_minus_E0_per_site":(Efn_exact_amp-E0)/N,
     "forms":{}}
global_min_step4=np.inf
for fname,(tf,As,Ex) in FORMS.items():
    D,tm,mk=tf(); Aexact=np.abs(As)
    den=Efn0-Ex
    out={"param":(Lbest if fname=="lambda_form" else abest),"EFN_A1_exact_minus_E0_per_site":(Ex-E0)/N,
         "n_rows_exact_signed_nonpositive":int((As<=0).sum()),"gain_denominator_per_site":den/N,"by_m":{}}
    # row slices of the kept/used entries
    rows_terms=[]; 
    for x in range(n):
        sl=slice(ptr[x],ptr[x+1]); sel=mk[sl]
        rows_terms.append(tm[sl][sel])
    nrow=np.array([len(t) for t in rows_terms]); out["n_offdiag_terms_min_max"]=[int(nrow.min()),int(nrow.max())]
    for mn in MN:
        # exact enumeration over all C(n_x,m) subsets: E[1/A^], E[A^], nonpositive fraction
        Einv=np.zeros(n); Eest=np.zeros(n); fneg=np.zeros(n)
        Afix=np.zeros(n); fixneg=0
        for x in range(n):
            t=rows_terms[x]; nn=len(t)
            if nn==0:
                Einv[x]=1/Aexact[x]; Eest[x]=Aexact[x]; Afix[x]=Aexact[x]; continue
            m=mvals(nn)[mn]
            if m==nn:
                est=np.array([D[x]+t.sum()])
            else:
                rg=np.random.default_rng(10**6+x)
                cb=np.argsort(rg.random((NDRAW,nn)),axis=1)[:,:m]   # uniform random m-subsets
                est=D[x]+(nn/m)*t[cb].sum(1)
            bad=est<=0
            fneg[x]=bad.mean()
            est=np.where(bad,Aexact[x],est)   # fallback to exact value
            Einv[x]=np.mean(1/est); Eest[x]=np.mean(est)
            # fixed subset seeded by x
            sub=np.random.default_rng(x).choice(nn,m,replace=False)
            e=D[x]+(nn/m)*t[sub].sum()
            if e<=0: fixneg+=1; e=Aexact[x]
            Afix[x]=e
        # step 4
        rbar=Aexact[C]*Einv[R]
        E4,viol=EFN_rmat(S,rbar)
        # bound check: product over violating pairs (need transposed lookup)
        rm=sp.csr_matrix((rbar,(R,C)),shape=(n,n)); prod=np.asarray(rm.multiply(rm.T)[R[viol],C[viol]]).ravel() if False else None
        rT=np.asarray(rm.T.tocsr()[R[viol],C[viol]]).ravel()
        minprod=float((rbar[viol]*rT).min())
        # step 5
        E5=EFN_amp(S,Afix)[0]
        # step 6
        rbad=Aexact[C]*0.8/Eest[R]
        E6,_=EFN_rmat(S,rbad)
        rbT=np.asarray(sp.csr_matrix((rbad,(R,C)),shape=(n,n)).T.tocsr()[R[viol],C[viol]]).ravel()
        out["by_m"][mn]={"frac_nonpositive_mean_over_rows":float(fneg.mean()),"frac_rows_with_any_nonpositive":float((fneg>0).mean()),
            "frac_nonpositive_max_row":float(fneg.max()),
            "step4_E_minus_E0":E4-E0,"step4_gain_kept":(Efn0-E4)/den,"min_product_rbar_xy_rbar_yx_violating":minprod,
            "step5_E_minus_E0":E5-E0,"step5_gain_kept":(Efn0-E5)/den,"step5_rows_fixed_nonpositive":int(fixneg),
            "step6_E_minus_E0":E6-E0,"step6_gain_kept":(Efn0-E6)/den,"step6_below_E0":bool(E6-E0<-1e-9),
            "step6_below_EFN_A1_exact":bool(E6<Ex-1e-10),"step6_min_product":float((rbad[viol]*rbT).min())}
        global_min_step4=min(global_min_step4,E4-E0)
        import resource; print('maxrss GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 'nmax',nrow.max(),flush=True); print(fname,mn,{k:(round(v,6) if isinstance(v,float) else v) for k,v in out["by_m"][mn].items()},flush=True)
    res["forms"][fname]=out
res["min_step4_eigenvalue_minus_E0"]=global_min_step4
res["BOUND_VIOLATED"]=bool(global_min_step4<-1e-9)
res["note"]=("fallback: a draw with estimate<=0 is replaced by |exact signed A1|; E[1/A^],E[A^] by Monte Carlo over 8000 uniform random m-subsets per row (exact when m=n_x); "
 "E[N^_y]=A1_exact(y). Lanczos E = Rayleigh quotient of S*A0 under full H with weights A0^2.")
os.makedirs(os.path.dirname(OUT),exist_ok=True)
json.dump(res,open(OUT,"w"),indent=1)
print("min step4 - E0:",global_min_step4,"BOUND_VIOLATED",res["BOUND_VIOLATED"]); print("wrote",OUT)
