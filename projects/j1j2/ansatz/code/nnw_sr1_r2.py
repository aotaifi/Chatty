"""nnw_sr1_r2.py: nnw_sr1_r1.py with the inputs changed for STORAGE_PROBLEM.md 'HOW LONG IS THE COPY'S MEMORY?, REGISTERED'.
usage: nnw_sr1_r2.py OUT. d_2 = chi_3 - T_3 (cycle6c2_store fit2 table - map2/lA_next). base_2 = 13 inputs (z from map2: 8 moments incl. lnB, h, ref_parts l_part; mapP2 l_part, c1_2, c2_2).
m=1 columns c1_1, c2_1; m=2 columns c1_0, c2_0. Sets: known base_2+d_2, broken base_2+shuffled c1_1, base_2, base_2+m1, base_2+m1+m2 (gate sets first). S as nnw_sr1.py."""
import os, sys, json, time, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
C='/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, C)
import bond_split as BS
OO='/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop'; CS='/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
CS2=f'{CS}/cycle6c2_store'; MAP=f'{CS2}/map2'; LPART=f'{CS2}/mapP2/l_part.npy'; T0=time.time()
P_CHI3=f'{CS2}/fit2/fit/tables/t_R.npy'; P_T3=f'{MAP}/lA_next.npy'; P_C12=f'{MAP}/l_part.npy'; P_C22=f'{MAP}/c2.npy'
P_C11=f'{CS2}/map1/l_part.npy'; P_C21=f'{CS2}/map1/c2.npy'; P_C10=f'{CS}/cycle6_store/map0/l_part.npy'; P_C20=f'{CS}/c6_c2/c2_0.npy'
import hashlib
for p_,h_ in ((P_CHI3,'84e4f97d'),(P_T3,'3a8af982'),(P_C12,'82524a19'),(P_C22,'76a5aa88'),(P_C11,'6c6d5220'),(P_C21,'eb3fac3d'),(P_C10,'ce35da48'),(P_C20,'ae43125f'),(LPART,'24e4e1a7')):
    m_=hashlib.md5(); f_=open(p_,'rb')
    for b_ in iter(lambda: f_.read(1<<24),b''): m_.update(b_)
    assert m_.hexdigest().startswith(h_),(p_,m_.hexdigest()); print('md5 ok',h_,p_,flush=True)
def log(m): print(f'[{time.time()-T0:7.0f}s] {m}', flush=True)
LP=f'{OO}/ref_parts/l_part.npy'; CH1='/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ratnet/lin_s1/la_table.npy'
MOM='/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/round2/moments'; A0='/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
n=np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); D=len(n); assert D==15804956 and n.sum()==9075135300
lB=np.load(A0).astype(np.float64); pt=np.load(f'{MAP}/p_out.npy').astype(np.float64)
assert abs((n*pt*pt).sum()-1)<1e-9
M=np.load(f'{MOM}/moments.npz'); NAMES=['mu_H','mu_K','mu_B','lnB','mu_KH','mu_BH','mu_KK','mu_BB']
F=np.stack([M[k] if k!='lnB' else lB for k in NAMES],1); assert np.isfinite(F).all(); del M
h=np.load(CH1).astype(np.float64)-lB; F=np.concatenate([F,h[:,None]],1)
for pth in (LP,LPART,P_C12,P_C22):
    ex=np.load(pth).astype(np.float64); assert ex.shape==(D,) and np.isfinite(ex).all(); F=np.concatenate([F,ex[:,None]],1)
assert F.shape[1]==13
wv=n*pt*pt; w=wv.copy()
Zr=np.empty(F.shape,np.float32)
for j in range(F.shape[1]): Zr[:,j]=(rankdata(F[:,j],method='average')/D).astype(np.float32)
del F; log(f'rank-transformed base13 {Zr.shape}, range [{Zr.min():.3g},{Zr.max():.3g}]')
g=np.load(f'{OO}/NNg/g.npy'); assert g.shape==(D,)
ag=np.abs(g); o=np.argsort(-ag); cs=np.cumsum(ag[o]); S=np.sort(o[:np.searchsorted(cs,0.95*cs[-1])+1]); log(f'|S|={len(S)}; sum|g| share {ag[S].sum()/ag.sum():.4f}')
den=float((g[S]**2/w[S]).sum())
chi3=np.load(P_CHI3).astype(np.float64); T3=np.load(P_T3).astype(np.float64); m1=[np.load(p).astype(np.float64) for p in (P_C11,P_C21)]; m2=[np.load(p).astype(np.float64) for p in (P_C10,P_C20)]
for a_ in [chi3,T3]+m1+m2: assert a_.shape==(D,) and np.isfinite(a_).all()
d=chi3-T3; log(f'd range [{d.min():.4g},{d.max():.4g}]; m1 ranges {[(float(x.min()),float(x.max())) for x in m1]}; m2 ranges {[(float(x.min()),float(x.max())) for x in m2]}'); del chi3,T3
rng=np.random.default_rng(11); SM=np.sort(rng.choice(D,200000,replace=False)); Q=np.union1d(S,SM); log(f'|sample|={len(SM)} |Q|={len(Q)} overlap {len(S)+len(SM)-len(Q)}')
inS=np.searchsorted(Q,S); inM=np.searchsorted(Q,SM)
perm=np.random.default_rng(7).permutation(D)
COLS=[('base2+d2',[d]),('base2+c1_1shuf',[m1[0][perm]]),('base2',[]),('base2+m1',m1),('base2+m1+m2',m1+m2)]   # gate sets first
KS=[16,64]; KM=max(KS)+1; res=dict(S=len(S),n_sample=len(SM),den=den)
def wR2(dv,dh,ww): 
    db=(ww*dv).sum()/ww.sum(); return float(1-(ww*(dv-dh)**2).sum()/(ww*(dv-db)**2).sum())
def knn_nb(ZZ,rows,tag):
    t=time.time(); tree=cKDTree(ZZ.astype(np.float64),leafsize=32,balanced_tree=False,compact_nodes=False)
    dist,idx=tree.query(ZZ[rows].astype(np.float64),k=KM+1,workers=8); del tree
    nb=np.empty((len(rows),KM),np.int64); nself=0
    for r in range(len(rows)):
        row=idx[r]; hit=np.nonzero(row==rows[r])[0]
        if len(hit): row=np.delete(row,hit[0]); nself+=1
        else: row=row[:KM]
        nb[r]=row[:KM]
    log(f'{tag}: tree+query {time.time()-t:.0f}s; self found {nself}/{len(rows)}'); return nb
for name,c in COLS:
    ZZ=np.concatenate([Zr]+[(rankdata(c_,method='average')/D).astype(np.float32)[:,None] for c_ in c],1)
    nb=knn_nb(ZZ,Q,name); del ZZ
    for k in KS:
        nk=nb[:,:k]; dh=(w[nk]*d[nk]).sum(1)/w[nk].sum(1)          # w-weighted mean of d over neighbours
        dS=d[S]; dhS=dh[inS]; wS=w[S]; dM=d[SM]; dhM=dh[inM]; wM=w[SM]
        res[f'{name}_k{k}']=dict(R2_sample=wR2(dM,dhM,wM),R2_S=wR2(dS,dhS,wS))
        log(f'{name} k={k}: {res[f"{name}_k{k}"]}')
    json.dump(res,open(f'{OUT}/nnw.json','w'),indent=1)
log('DONE nnw'); open(f'{OUT}/DONE_ALL','w').write('ok')
