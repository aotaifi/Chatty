import numpy as np
from scipy.optimize import minimize
exec(open('fn_toy.py').read().split('for D in')[0])
def gopt(H,s,D):
    l=np.log(np.abs(EFN(H,s,np.ones(D))[1]))
    for k in range(4000):
        l=0.8*l+0.2*np.log(np.abs(EFN(H,s,np.exp(l))[1])); l-=l.max()
    return np.exp(l)
out=[]
for seed in range(60):
  rng=np.random.default_rng(seed); D=[4,6,8][seed%3]
  s=np.sign(rng.normal(size=D)); a=np.abs(rng.normal(size=(D,D))); a=(a+a.T)/2
  flip=np.triu(rng.random((D,D))<0.35,1); flip=flip|flip.T
  H=-np.outer(s,s)*a*np.where(flip,-0.5,1.0); np.fill_diagonal(H,rng.normal(size=D))
  try: gs=gopt(H,s,D)
  except Exception: continue
  E,phi,w,v=EFN(H,s,gs); A,viol=HFN(H,s,gs)
  if viol.sum()<2 or np.min(np.abs(phi))<1e-4: continue
  phi=np.abs(phi); sc=np.max(np.abs(phi-gs/np.linalg.norm(gs)))
  r=minimize(lambda l:EFN(H,s,np.exp(l))[0],np.log(gs)+0.2*rng.normal(size=D),method='BFGS',options={'gtol':1e-10})
  f1=first(H,s,gs,rng.normal(size=D))
  rat=[]
  for t in range(500):
    d=rng.normal(size=D)
    vx=np.array([sum(abs(H[x,y])*gs[y]/gs[x]*(d[y]-d[x]) for y in range(D) if viol[x,y]) for x in range(D)])
    L=0.5*sum(phi[x]**2*abs(H[x,y])*gs[y]/gs[x]*(d[y]-d[x])**2 for x in range(D) for y in range(D) if viol[x,y])
    R=sum((v[:,n]@(vx*v[:,0]))**2/(w[n]-w[0]) for n in range(1,D))
    if t==0:
      e=1e-3; exl=(EFN(H,s,gs*np.exp(e*d))[0]+EFN(H,s,gs*np.exp(-e*d))[0]-2*E)/(2*e**2); chk=(exl,L,R)
    rat.append(R/L)
  rat=np.array(rat)
  print(f"seed{seed} D={D} nviol={viol.sum()//2} selfcons={sc:.0e} E*-minBFGS={E-r.fun:.1e} 1st@g*={f1:.0e} | exact2nd={chk[0]:.5f} L-R={chk[1]-chk[2]:.5f} (L={chk[1]:.5f} R={chk[2]:.5f}) | R/L med={np.median(rat):.2f} max={rat.max():.2f} gap={w[1]-w[0]:.2f}")
