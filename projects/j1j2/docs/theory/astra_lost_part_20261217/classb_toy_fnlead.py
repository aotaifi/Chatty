import numpy as np
from mpmath import mp, matrix, det as mdet, inverse
rng=np.random.default_rng(7)
n=6
def adj2(M): return np.array([[M[1,1],-M[0,1]],[-M[1,0],M[0,0]]])
F=rng.normal(size=(n,n)); Fi=np.linalg.inv(F)
# (1) single bond
U=rng.normal(size=(n,2)); V=rng.normal(size=(n,2)); M=V.T@Fi@U
for lam in (0.3,-2.0,5.0):
    N=np.outer([1,0],[1,0])@adj2(M)
    lhs=np.linalg.det(F+lam*U@N@V.T)/np.linalg.det(F)
    sq=np.linalg.det(F+lam*U@(adj2(M)/2)@V.T)/np.linalg.det(F)
    print("single",lam,lhs,1+lam*np.linalg.det(M),"| square",sq,(1+lam*np.linalg.det(M)/2)**2)
# (2) multi-bond lemma
B=4; Us=[rng.normal(size=(n,2)) for _ in range(B)]; Vs=[rng.normal(size=(n,2)) for _ in range(B)]
lam=rng.normal(size=B)
def build(F):
    Fi=np.linalg.inv(F); us=[];vts=[]
    for U,V in zip(Us,Vs):
        M=V.T@Fi@U; us.append(U[:,0]); vts.append((np.array([1,0])@adj2(M))@V.T)
    return Fi,np.array(us).T,np.array(vts)   # us n x B, vts B x n
Fi,us,vts=build(F)
G=vts@Fi@us
print("multi",np.linalg.det(F+us@np.diag(lam)@vts)/np.linalg.det(F),np.linalg.det(np.eye(B)+np.diag(lam)@G))
# (3) near a simple zero: F(eps)=F0+eps*E with det F0=0, high precision
mp.dps=60
F0=F.copy(); u,s,vt=np.linalg.svd(F0); s[-1]=0; F0=u@np.diag(s)@vt
E=rng.normal(size=(n,n))
def psiB(eps,nb):
    Fm=matrix((F0+eps*E).tolist()); Fim=inverse(Fm); acc=Fm.copy()
    for k in range(nb):
        U=matrix(Us[k].tolist()); V=matrix(Vs[k].tolist()); M=V.T*Fim*U
        adj=matrix([[M[1,1],-M[0,1]],[-M[1,0],M[0,0]]])
        e1=matrix([[1,0]]); vt_=e1*adj*V.T; ucol=U[:,0]
        acc=acc+float(lam[k])*ucol*vt_
    return mdet(acc), mdet(Fm)
for nb in (1,2,3):
    print("bonds",nb,[ (float(psiB(e,nb)[0]), float(psiB(e,nb)[1])) for e in (1e-2,1e-4,1e-6,1e-8)])
