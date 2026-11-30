import numpy as np
rng=np.random.default_rng(1)
def evar(c,E):   # Rayleigh quotient above E0=0
    return (c*c*E).sum()/(c*c).sum()
def best_lanczos(c,E):
    # exact optimum over alpha of (1+alpha(H-e))c, e = evar: scan by solving 2x2 generalized problem in span{c,Hc}
    v0=c; v1=E*c
    S=np.array([[v0@v0,v0@v1],[v1@v0,v1@v1]]); H=np.array([[v0@(E*v0),v0@(E*v1)],[v1@(E*v0),v1@(E*v1)]])
    w=np.linalg.eigvals(np.linalg.solve(S,H)).real
    return w.min()
for trial in range(6):
    n=400
    E=np.concatenate([[0.0],np.sort(rng.gamma(shape=rng.uniform(1,8),scale=1.0,size=n-1))+0.2])
    c=np.concatenate([[1.0],1e-3*rng.normal(size=n-1)])
    w=c[1:]**2; D=E[1:]
    m=lambda k:(w*D**k).sum()
    r=m(2)*m(4)/m(3)**2
    for beta in (-1e-3,):
        c1=(1+beta*E)*c           # small power-type round
        c1b=c1.copy()
        bare=evar(c,E)-evar(c1,E)
        surv=best_lanczos(c,E)-best_lanczos(c1,E)
        # broken version: predict with r-1 replaced by 1 - m2^2/(m1 m3)
        broken=1-m(2)**2/(m(1)*m(3))
        print(f"trial {trial}: measured surviving share {surv/bare:.4f}  predicted r-1 {r-1:.4f}  broken formula {broken:.4f}")
