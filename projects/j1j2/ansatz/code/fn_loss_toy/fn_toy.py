import numpy as np, scipy.linalg as sl
rng=np.random.default_rng(7)
def build(D):
    H=rng.normal(size=(D,D)); H=(H+H.T)/2; np.fill_diagonal(H,rng.normal(size=D))
    s=np.sign(rng.normal(size=D)); return H,s
def HFN(H,s,g):
    D=len(g); A=np.diag(np.diag(H)).astype(float)
    viol=np.zeros((D,D),bool)
    for x in range(D):
        for y in range(D):
            if x==y: continue
            if s[x]*H[x,y]*s[y]<=0: A[x,y]=H[x,y]
            else: viol[x,y]=True; A[x,x]+=abs(H[x,y])*g[y]/g[x]
    return A,viol
def EFN(H,s,g):
    w,v=np.linalg.eigh(HFN(H,s,g)[0]); return w[0],v[:,0],w,v
def first(H,s,g,d):
    A,viol=HFN(H,s,g); E,phi,_,_=EFN(H,s,g)
    return sum(phi[x]**2*abs(H[x,y])*g[y]/g[x]*(d[y]-d[x]) for x in range(len(g)) for y in range(len(g)) if viol[x,y])
for D in (4,6):
  H,s=build(D); g=np.exp(rng.normal(size=D))
  print(f"--- D={D} configs, violated bonds={int(HFN(H,s,g)[1].sum()//2)}")
  # (1) finite difference at generic g, both ends included
  d=rng.normal(size=D); eps=1e-5
  fd=(EFN(H,s,g*np.exp(eps*d))[0]-EFN(H,s,g*np.exp(-eps*d))[0])/(2*eps)
  # broken version: only one end of each violated bond (x<y)
  A,viol=HFN(H,s,g); phi=EFN(H,s,g)[1]
  half=sum(phi[x]**2*abs(H[x,y])*g[y]/g[x]*(d[y]-d[x]) for x in range(D) for y in range(D) if viol[x,y] and x<y)
  print(f"(1) generic g: FD dE/de={fd:.8f}  formula={first(H,s,g,d):.8f}  one-end-only={half:.8f}")
  # self-consistent optimum g*=phi*
  gs=np.abs(EFN(H,s,np.ones(D))[1])+1e-12
  for it in range(2000): gs=np.abs(EFN(H,s,gs)[1])
  E0=EFN(H,s,gs)[0]
  res=minimize=None
  from scipy.optimize import minimize
  r=minimize(lambda l: EFN(H,s,np.exp(l))[0], np.log(gs)+0.3*rng.normal(size=D),method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-14,'maxiter':40000})
  print(f"E_FN[phi*]={E0:.10f}  min_g E_FN (NM from perturbed)={r.fun:.10f}  first-order at g*: {first(H,s,gs,d):.2e}")
  # second order: leading L and relaxation R, vs exact
  E,phi,w,v=EFN(H,s,gs); A,viol=HFN(H,s,gs)
  ratios=[]
  for trial in range(2000):
    d=rng.normal(size=D)
    vx=np.array([sum(abs(H[x,y])*gs[y]/gs[x]*(d[y]-d[x]) for y in range(D) if viol[x,y]) for x in range(D)])
    L=0.5*sum(phi[x]**2*abs(H[x,y])*gs[y]/gs[x]*(d[y]-d[x])**2 for x in range(D) for y in range(D) if viol[x,y])
    R=sum((v[:,n]@(vx*phi))**2/(w[n]-w[0]) for n in range(1,D))
    if trial<3:
      e=1e-3; ex=(EFN(H,s,gs*np.exp(e*d))[0]-E0)/e**2
      print(f"  delta#{trial}: exact loss/e^2={ex:.6f}  L={L:.6f}  R={R:.6f}  L-R={L-R:.6f}")
    ratios.append(R/L)
  ratios=np.array(ratios); print(f"  R/L over 2000 random delta: median={np.median(ratios):.3f} max={ratios.max():.3f}")
  # generic g (not optimal): first-order term vs regression residual direction delta=ln(phi*)-ln g projected
  g=gs*np.exp(0.5*rng.normal(size=D))
  dtoward=np.log(gs)-np.log(g); print(f"  off-optimum g: first-order along delta toward phi*: {first(H,s,g,dtoward):.4f} (systematically negative), E_FN[g]-E*={EFN(H,s,g)[0]-E0:.4f}")
