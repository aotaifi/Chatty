#!/usr/bin/env python3
"""One exact 4x6 general-PP point, not an optimized 4x6 growth campaign.

Generalizes the sibling's validated bit-basis Hamiltonian/orbit construction
to a rectangle. SciPy eigensolvers are reused; determinants and derivatives
are streamed. Writes arrays to scratch and compact tables to this directory.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
sys.dont_write_bytecode=True
import argparse,ctypes,hashlib,math,subprocess,time
from pathlib import Path
import numpy as np
from scipy import sparse,linalg
from scipy.sparse.linalg import eigsh,lobpcg
from growth_rule_check import normalize,table,dump,HERE
from restricted_growth_check import cofactor,concentration,DEFAULT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scratch',type=Path,default=DEFAULT)
    p.add_argument('--chunk',type=int,default=12000);p.add_argument('--skip-fn',action='store_true');args=p.parse_args()
    scratch=args.scratch;lx,ly=4,6;N=24;dim=math.comb(N,N//2);started=time.time()
    src=HERE/'gfmc_kernel.cpp';so=scratch/('kernels_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not so.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));fun=lib.rectangular_orbits;fun.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5;fun.restype=ctypes.c_int
    states=np.empty(dim,np.uint32);lookup=np.empty(1<<N,np.int32);orb=np.empty(dim,np.int32)
    representatives=np.empty(dim,np.int32);sizes=np.zeros(dim,np.int32)
    n=fun(lx,ly,states.ctypes.data,lookup.ctypes.data,orb.ctypes.data,representatives.ctypes.data,sizes.ctypes.data)
    representatives=representatives[:n].copy();sizes=sizes[:n].copy();rs=states[representatives]
    spin=2*((rs[:,None]>>np.arange(N))&1).astype(np.int8)-1
    suba=np.array([(i%lx+i//lx)%2==0 for i in range(N)])
    bonds=[]
    for i in range(N):
        x,y=i%lx,i//lx
        bonds.extend([(i,(x+1)%lx+lx*y,1.),(i,x+lx*((y+1)%ly),1.),
                      (i,(x+1)%lx+lx*((y+1)%ly),.5),(i,(x-1)%lx+lx*((y+1)%ly),.5)])
    diagonal=np.zeros(n);rr=[[],[]];cc=[[],[]];vv=[[],[]]
    for i,j,coupling in bonds:
        diagonal+=coupling*.25*spin[:,i]*spin[:,j]
        rows=np.flatnonzero(spin[:,i]!=spin[:,j]);dest=orb[lookup[rs[rows]^(1<<i)^(1<<j)]]
        k=0 if coupling==1 else 1
        rr[k].extend(rows);cc[k].extend(dest);vv[k].extend(coupling*.5*np.sqrt(sizes[rows]/sizes[dest]))
    B,Q=[sparse.csr_matrix((vv[k],(rr[k],cc[k])),shape=(n,n)) for k in range(2)]
    H=sparse.diags(diagonal)-B+Q
    symmetry_error=sparse.linalg.norm(H-H.T)
    assert symmetry_error<1e-11
    rng=np.random.default_rng(2026121503)
    ev,vec=eigsh(H,k=2,which='SA',v0=rng.normal(size=n),tol=1e-11)
    edres=linalg.norm(H@vec[:,0]-ev[0]*vec[:,0])
    ii,jj=np.triu_indices(N,1);params=len(ii);index=np.zeros((N,N),int);index[ii,jj]=index[jj,ii]=np.arange(params)
    dist=np.zeros((N,N),int)
    for i in range(N):
        for j in range(N):
            dx=min(abs(i%lx-j%lx),lx-abs(i%lx-j%lx));dy=min(abs(i//lx-j//lx),ly-abs(i//lx-j//lx));dist[i,j]=dx*dx+dy*dy
    noise=rng.normal(size=(N,N));noise=(noise+noise.T)/2
    f=(dist==1)+.22*(dist==2)-.13*(dist==4)+.07*(dist==5)+.2*noise
    np.fill_diagonal(f,0.)
    raw=np.empty(dim);pvec=np.zeros(n);jac=np.zeros((n,params));normsizes=np.sqrt(sizes)
    for start in range(0,dim,args.chunk):
        stop=min(dim,start+args.chunk);st=states[start:stop]
        bits=((st[:,None]>>np.arange(N))&1).astype(bool)
        up=np.nonzero(bits)[1].reshape(-1,N//2);down=np.nonzero(~bits)[1].reshape(-1,N//2)
        idx=index[up[:,:,None],down[:,None,:]];M=f[up[:,:,None],down[:,None,:]]
        det,cof=cofactor(M) if N==16 else cof_general(M)
        parity=(-1.)**(up.sum(axis=1)+bits[:,suba].sum(axis=1))
        amp=parity*det;raw[start:stop]=amp
        pvec+=np.bincount(orb[start:stop],weights=amp,minlength=n)
        accum=orb[start:stop,None,None]*params+idx
        jac+=np.bincount(accum.ravel(),weights=(parity[:,None,None]*cof).ravel(),minlength=n*params).reshape(n,params)
        if start%(20*args.chunk)==0:print('determinants',stop,'/',dim,flush=True)
    pvec/=normsizes;jac/=normsizes[:,None];y,jac=normalize(pvec,jac)
    e=float(y@(H@y));r=H@y-e*y
    u,s,vh=linalg.svd(jac,full_matrices=False);rank=int(sum(s>s[0]*1e-9));old=np.column_stack([y,u[:,:rank]])
    rp=r-old@(old.T@r)
    seeds=[]
    for i,j,coupling in bonds:
        opp=((states>>i)&1)!=((states>>j)&1)
        dest=states.copy();dest[opp]^=(1<<i)|(1<<j)
        values=-raw[lookup[dest]]
        if suba[i]!=suba[j]:values[opp]*=-1
        seed=np.bincount(orb,weights=values,minlength=n)/normsizes
        seeds.append(seed/linalg.norm(pvec))
    seeds=np.column_stack(seeds);w=seeds-old@(old.T@seeds)
    uw,sw,_=linalg.svd(w,full_matrices=False);rankw=int(sum(sw>linalg.svdvals(seeds)[0]*1e-9));qw=uw[:,:rankw]
    rhs=-sum(c for _,_,c in bonds)/4*y-.5*seeds@np.array([c for _,_,c in bonds])
    row=dict(lattice='4x6',status='unoptimized_general_PP_point',full_dimension=dim,symmetry_dimension=n,parameters=params,
             tangent_rank=rank,evar_per_site=e/N,E0_per_site=ev[0]/N,ED_residual=edres,
             old_var_share=1-(rp@rp)/(r@r),unresolved_variance=rp@rp,bond_incremental_rank=rankw,
             bond_share_unresolved=linalg.norm(qw.T@rp)**2/(rp@rp),
             bond_closure_error=linalg.norm(rhs-H@y)/linalg.norm(H@y),
             var_low_amplitude_decile=concentration(y,rp,sizes),symmetry_error=symmetry_error)
    if not args.skip_fn:
        cb=B.tocoo();cq=Q.tocoo()
        mb=y[cb.row]*y[cb.col]<0;mq=y[cq.row]*y[cq.col]>0
        C=sparse.csr_matrix((np.r_[-cb.data[mb],cq.data[mq]],(np.r_[cb.row[mb],cq.row[mq]],np.r_[cb.col[mb],cq.col[mq]])),shape=(n,n))
        V=(C@y)/y;MF=H-C+sparse.diags(V);sgn=np.sign(y)
        D=sparse.diags(sgn);M=D@MF@D
        pre=sparse.diags(1/(M.diagonal()-ev[0]+1))
        ef,phi,history=lobpcg(M,abs(y)[:,None],M=pre,largest=False,tol=1e-8,maxiter=1800,retResidualNormsHistory=True)
        phi=phi[:,0]*sgn;fnres=linalg.norm(MF@phi-ef[0]*phi)
        gamma=y*(C@(phi*phi/y))-phi*phi*V;g=gamma/y;gp=g-old@(old.T@g)
        d=-u[:,:rank]@(u[:,:rank].T@g);d/=linalg.norm(d);O=d/y
        A=(C@(y*O))/y-V*O;m=abs(y*phi);m/=m.sum();mu=m@A;variance=m@((A-mu)**2)
        row.update(efn_per_site=ef[0]/N,FN_residual=fnres,FN_converged=bool(fnres<1e-7),
                   old_fn_share=1-(gp@gp)/(g@g),fn_low_amplitude_decile=concentration(y,gp,sizes),
                   bond_fn_share_unresolved=linalg.norm(qw.T@gp)**2/(gp@gp),
                   natural_mixed_signal=2*mu,natural_exact_signal=(phi*phi)@A,
                   natural_per_sample_SNR=abs(mu)/np.sqrt(variance),
                   mixed_local_energy_variance=m@((H@y/y-ef[0])**2),
                   mixed_bad_bond_weight=m@V,fn_state_distance=min(linalg.norm(phi-y),linalg.norm(phi+y)))
        np.savez_compressed(scratch/'rectangle_fn.npz',phi=phi,gradient=g,Ad=A,mixed=m,history=history)
    row['seconds']=time.time()-started
    table(HERE/'rectangle_point.tsv',[row]);dump(HERE/'rectangle_point.json',row)
    np.savez_compressed(scratch/'rectangle_point.npz',states=states,orbit=orb,sizes=sizes,f=f,y=y,jac=jac,rperp=rp,bond_seeds=seeds)
    print(row,flush=True)


def cof_general(M):
    det=np.linalg.det(M);cof=np.empty_like(M);n=M.shape[1]
    good=abs(det)>1e-13*np.maximum(1.,np.max(abs(M),axis=(1,2)))**n
    cof[good]=det[good,None,None]*np.linalg.inv(M[good]).transpose(0,2,1)
    if np.any(~good):
        u,s,vh=np.linalg.svd(M[~good]);prod=np.stack([np.prod(np.delete(s,k,axis=1),axis=1) for k in range(n)],axis=1)
        cof[~good]=(np.linalg.det(u)*np.linalg.det(vh))[:,None,None]*np.einsum('nik,nk,nkj->nij',u,prod,vh)
    return det,cof


if __name__=='__main__':main()
