# Check: a product of local exchange steps on a pair state equals an average over one sign per
# (bond, direction) of free-fermion (Gaussian) gates, each term again a pair state.
import numpy as np, itertools
from scipy.linalg import expm
rng=np.random.default_rng(3); N=3; M=2*N           # modes: up i -> i, down i -> N+i
I2=np.eye(2); Z=np.diag([1.,-1.]); sm=np.array([[0,1],[0,0.]])   # annihilation
def kron(ops):
    out=np.array([[1.]])
    for o in ops: out=np.kron(out,o)
    return out
c=[kron([Z]*m+[sm]+[I2]*(M-m-1)) for m in range(M)]; cd=[x.T for x in c]
vac=np.zeros(2**M); vac[0]=1
def pair_state(f):
    G=sum(f[k,l]*cd[k]@cd[N+l] for k in range(N) for l in range(N))
    return expm(G)@vac
f=rng.normal(size=(N,N)); D=pair_state(f)
bonds=[(0,1),(1,2),(0,2)]; a=0.37
# directed exchange pieces: (i up, j dn) -> (j up, i dn), and the reverse
dirs=[(i,j) for (i,j) in bonds]+[(j,i) for (i,j) in bonds]
A=[cd[j]@c[i] for (i,j) in dirs]; B=[cd[N+i]@c[N+j] for (i,j) in dirs]
Id=np.eye(2**M)
exact=D.copy()
for Ab,Bb in zip(A,B): exact=(Id+a*a*Ab@Bb)@exact          # product of local exchange steps
avg=np.zeros_like(D); maxerr_pair=0
for s in itertools.product([1,-1],repeat=len(dirs)):
    psi=D.copy(); fs=f.copy()
    for sb,(i,j),Ab,Bb in zip(s,dirs,A,B):
        psi=(Id+sb*a*Ab)@((Id+sb*a*Bb)@psi)
        R=np.eye(N); R[j,i]+=sb*a; C=np.eye(N); C[i,j]+=sb*a
        fs=R@fs@C.T
    maxerr_pair=max(maxerr_pair,np.abs(psi-pair_state(fs)).max())
    avg+=psi/2**len(dirs)
print("each sign term is a pair state: max err",maxerr_pair)
print("sign average = product of exchange steps: max err",np.abs(avg-exact).max(),"| norm",np.abs(exact).max())
# and on one-electron-per-site configurations the exchange step acts as the spin exchange (up to sign convention)
def idx(up,dn):
    occ=[0]*M
    for i in up: occ[i]=1
    for i in dn: occ[N+i]=1
    return int("".join(map(str,occ)),2)
x=idx([0,2],[1]); y=idx([1,2],[0])
one=(Id+a*a*A[0]@B[0])@D
print("single step at x: D(x) + a^2 * (+-)D(Px):",one[y]-D[y], "vs a^2*D(x) =",a*a*D[x])
