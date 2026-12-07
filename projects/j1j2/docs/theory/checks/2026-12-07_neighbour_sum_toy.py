import numpy as np, itertools, scipy.sparse as sp, scipy.sparse.linalg as sla
rng=np.random.default_rng(1)
def bonds(L):
    b1=[];b2=[]
    for x in range(L):
        for y in range(L):
            i=x*L+y
            b1+= [(i,((x+1)%L)*L+y),(i,x*L+(y+1)%L)]
            b2+= [(i,((x+1)%L)*L+(y+1)%L),(i,((x+1)%L)*L+(y-1)%L)]
    return b1,b2
L=4;N=L*L;J2=0.5;b1,b2=bonds(L)
states=[s for s in itertools.combinations(range(N),N//2)]
cfg=np.zeros((len(states),N),int)
for k,s in enumerate(states): cfg[k,list(s)]=1
idx={c.tobytes():k for k,c in enumerate(cfg)}
rows=[];cols=[];vals=[];D=np.zeros(len(cfg))
for k,c in enumerate(cfg):
    for (i,j),J in [(b,1.0) for b in b1]+[(b,J2) for b in b2]:
        sz=(c[i]-.5)*(c[j]-.5); D[k]+=J*sz
        if c[i]!=c[j]:
            d=c.copy(); d[i],d[j]=c[j],c[i]
            rows.append(k);cols.append(idx[d.tobytes()]);vals.append(J/2)
Hoff=sp.csr_matrix((vals,(rows,cols)),shape=(len(cfg),)*2); H=Hoff+sp.diags(D)
w,v=sla.eigsh(H,k=1,which='SA'); g=v[:,0]
print("4x4 E0/N",w[0]/N)
# bond correlations -> antiparallel probability
c1=np.mean([np.sum(g**2*((cfg[:,i]-.5)*(cfg[:,j]-.5))) for i,j in b1]); c2=np.mean([np.sum(g**2*((cfg[:,i]-.5)*(cfg[:,j]-.5))) for i,j in b2])
p1=.5-2*c1;p2=.5-2*c2; print("SzSz nn,nnn",c1,c2,"P_anti",p1,p2,"-> 8x8 z est",128*p1+128*p2)
# 8x8 counts
b1_8,b2_8=bonds(8)
def z8(c): return sum(c[i]!=c[j] for i,j in b1_8+b2_8)
rand=[z8(rng.permutation([0]*32+[1]*32)) for _ in range(2000)]
neel=np.array([(x+y)%2 for x in range(8) for y in range(8)]); stripe=np.array([x%2 for x in range(8) for y in range(8)])
print("8x8 z random mean/min/max",np.mean(rand),min(rand),max(rand),"neel",z8(neel),"stripe",z8(stripe), "exact random 256*2048/4032=",256*2048/4032)
# distinct configs within 2 swaps of a Neel-ish config (cost of R1 on G)
def nbrs(c):
    out=[]
    for i,j in b1_8+b2_8:
        if c[i]!=c[j]:
            d=c.copy(); d[i],d[j]=c[j],c[i]; out.append(d)
    return out
c=neel.copy()
for _ in range(6):  # some random swaps to make it typical
    d=nbrs(c); c=d[rng.integers(len(d))]
n1=nbrs(c); s2=set()
for d in n1:
    for e in nbrs(d): s2.add(e.tobytes())
print("z(x)",len(n1),"sum_y z(y)",sum(len(nbrs(d)) for d in n1),"distinct 2-hop configs",len(s2|{d.tobytes() for d in n1}))
# ---- claim 1 checks on random signed state
a=np.exp(rng.normal(size=len(cfg))*0.7); S=np.where(rng.random(len(cfg))<0.3,-1,1)*np.sign(g+1e-15)
psi=S*a; Hp=H@psi; nrm=psi@psi; E=psi@Hp/nrm; EL=Hp/psi; B=(Hoff@psi)/psi
assert np.allclose(EL,D+B)
xs=rng.choice(len(cfg),400,replace=False); ok=0;bad=0;maxerr=0
for x in xs:
    q=psi.copy(); q[x]*=-1; dE=q@(H@q)/nrm-E
    maxerr=max(maxerr,abs(dE-(-4*a[x]**2*B[x]/nrm)))
    ok+= (dE<0)==(EL[x]>D[x]); bad+= (dE<0)==(EL[x]>E)
print("single flip: max|dE-(-4a^2B/N)|",maxerr,"R1(E_L>H_xx) agrees",ok,"/400; broken(E_L>E) agrees",bad,"/400")
# complex: Re criterion
pc=psi*np.exp(1j*rng.normal(size=len(cfg))*0.3); Hc=H@pc; nc=np.vdot(pc,pc).real; Ec=np.vdot(pc,Hc).real/nc; ELc=Hc/pc
okc=okre=0
for x in xs[:200]:
    q=pc.copy(); q[x]*=-1; dE=np.vdot(q,H@q).real/nc-Ec
    okre+=(dE<0)==(ELc[x].real>D[x]); okc+=(dE<0)==(abs(ELc[x])>abs(D[x]))
print("complex: Re E_L>H_xx agrees",okre,"/200; |E_L|>|H_xx| agrees",okc,"/200")
# simultaneous flips: all R1 rows at once
F=B>0; q=psi.copy(); q[F]*=-1; Eall=q@(H@q)/nrm
pred_single=E-4*np.sum(a[F]**2*B[F])/nrm
cross=E-4*sum(psi[x]*(Hoff[x]@psi)[0] - psi[x]*sum(Hoff[x,y]*psi[y] for y in Hoff[x].indices if F[y]) for x in np.where(F)[0])/nrm
print("all-R1 simultaneous: E",E,"->",Eall,"; sum of single-flip gains predicts",pred_single,"; boundary-only formula",cross)
# adversarial pair: two adjacent rows whose B is dominated by their mutual bond
x=np.argmax(B*(B>0)); y=Hoff[x].indices[np.argmax([Hoff[x,yy]*psi[x]*psi[yy] for yy in Hoff[x].indices])]
p2=psi.copy(); 
for z_ in Hoff[x].indices:
    if z_!=y: p2[z_]=-np.sign(psi[x])*abs(p2[z_])*1e-3
for z_ in Hoff[y].indices:
    if z_!=x: p2[z_]=-np.sign(p2[y])*abs(p2[z_])*1e-3
H2=H@p2;n2=p2@p2;E2=p2@H2/n2;B2=(Hoff@p2)/p2
print("pair: B(x),B(y)",B2[x],B2[y])
for flip in [[x],[y],[x,y]]:
    q=p2.copy(); q[flip]*=-1; print("  flip",len(flip),"dE",q@(H@q)/n2-E2)
# lagged R1: decision on psi vs on psi*u
Hpsi=Hp; alpha=-1/(np.max(EL)-E)*0.5  # some alpha<0
for alpha in [-0.002,-0.01,-0.05]:
    u=1+alpha*(EL-E); pk=psi*u
    Bk=(Hoff@pk)/pk
    lag=B>0; true=Bk>0
    # as absolute sign: sign(-Hoff psi)
    print(f"alpha {alpha}: frac u<0 {np.mean(u<0):.3f}; lagged vs on-psi_k R1 decision disagree on {np.mean(lag!=true):.3f} (weighted by psi_k^2: {np.sum(pk**2*(lag!=true))/np.sum(pk**2):.3f})")
    # toggle composition: R1-lag toggle applied after Lanczos toggle
    both=(u<0)&lag; print("    rows flipped by both (toggle cancels):",np.mean(both), " Lanczos-flipped rows also R1-lag-flipped:",np.mean(lag[u<0]) if np.any(u<0) else None)
