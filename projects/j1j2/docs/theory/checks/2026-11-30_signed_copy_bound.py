import numpy as np
rng=np.random.default_rng(7)
def hfn(H,psi):
    n=len(psi); Hf=np.diag(np.diag(H)).astype(float)
    for x in range(n):
        for y in range(x+1,n):
            h=H[x,y]
            if h==0: continue
            if psi[x]*h*psi[y]<0: Hf[x,y]=Hf[y,x]=h          # kept
            else:                                             # violating: to the diagonal
                Hf[x,x]+=abs(h)*abs(psi[y]/psi[x]); Hf[y,y]+=abs(h)*abs(psi[x]/psi[y])
    return Hf
def gs(Hf):
    w,U=np.linalg.eigh(Hf); return w[0],U[:,0]
def bound_terms(H,t,b,Phi,flip_D=1.0):
    n=len(t); B=C=Dd=0.0; phi=np.abs(Phi)
    for x in range(n):
        for y in range(x+1,n):
            h=H[x,y]
            if h==0: continue
            kt=t[x]*h*t[y]<0; kb=b[x]*h*b[y]<0
            rt=abs(t[y]/t[x]); rb=abs(b[y]/b[x]); a=abs(h)
            if (not kt) and (not kb): B+=a*((rb-rt)*phi[x]**2+(1/rb-1/rt)*phi[y]**2)
            elif kt and (not kb):     C+=a*(np.sqrt(rb)*phi[x]+phi[y]/np.sqrt(rb))**2
            elif (not kt) and kb:     Dd+=-flip_D*a*(np.sqrt(rt)*phi[x]-phi[y]/np.sqrt(rt))**2
    return B,C,Dd
viol=0; tot=0; worst=0; brok=0; rows=[]
for trial in range(300):
    n=24
    A=rng.normal(size=(n,n)); H=(A+A.T)/2; H[rng.random((n,n))<0.6]=0; H=np.triu(H,1); H=H+H.T
    np.fill_diagonal(H,rng.normal(size=n))
    t=rng.normal(size=n); t[np.abs(t)<0.05]=0.05
    scale=rng.choice([0.02,0.1,0.3,1.0])
    b=t+scale*rng.normal(size=n)*np.abs(t)**rng.choice([0.0,1.0])   # absolute or relative errors; signs may flip
    b[np.abs(b)<1e-3]=1e-3
    Ft,Phi=gs(hfn(H,t)); Fb,_=gs(hfn(H,b))
    # the eigenvector of H_FN[t] has the sign pattern of t on its support (sign-free gauge): use it as the trial
    B,C,Dd=bound_terms(H,t,b,Phi)
    lhs=Fb-Ft; rhs=B+C+Dd
    # direct evaluation of the Rayleigh quotient, independent of the closed forms
    direct=Phi@hfn(H,b)@Phi-Ft
    tot+=1; viol+= lhs>rhs+1e-10; worst=max(worst,lhs-rhs)
    Bb,Cb,Db=bound_terms(H,t,b,Phi,flip_D=-1.0); brok+= lhs>(Bb+Cb+Db)+1e-10 or abs((Bb+Cb+Db)-direct)>1e-8
    rows.append((abs(rhs-direct), (np.sign(t)!=np.sign(b)).sum()))
print("instances",tot,"| bound violated",viol,"| max(lhs-rhs)",f"{worst:.2e}","| closed form vs direct Rayleigh max diff",f"{max(r[0] for r in rows):.1e}","| instances with sign changes",sum(r[1]>0 for r in rows),"| broken (D sign flipped) fails closed-form match in",brok)
