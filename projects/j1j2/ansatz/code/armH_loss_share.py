import numpy as np
l1=np.load('/scratch/a/A.Otaifi/ansatz_runs/rangelimit_6x6/rounds23/lA_1.npy')
l0=np.load('/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy')
n=np.load('/project/theorie/a/A.Otaifi/Chatty/runs/stall6/csr/norb.npy').astype(float)
def norm(la):
    a=la-la.max(); return a-0.5*np.log(np.sum(n*np.exp(2*a)))
L1=norm(l1); L0=norm(l0)
dec=np.floor(2*L1/np.log(10)).astype(int)
r=l1-l0
w=np.zeros_like(n)
for d in range(-5,-14,-1):
    m=dec==d; w[m]=n[m]/n[m].sum()/9
print('trained weight total',w.sum(), 'orbits outside -5..-13 decades frac', np.mean(w==0))
c=np.sum(w*r)/w.sum(); e=r-c
L=np.sum(w*e*e); print('step-0 value loss (stratified)',L)
wb=n*np.exp(2*L1); wb/=wb.sum()  # Born weight of A_1
cb=np.sum(wb*r); eb=r-cb
for lo,hi in [(0,0.1),(0.1,0.5),(0.5,2),(2,1e9)]:
    m=(np.abs(e)>=lo)&(np.abs(e)<hi)
    print(f'|e| in [{lo},{hi}): train-weight {w[m].sum():.3f}  train-loss share {np.sum(w[m]*e[m]**2)/L:.3f}  Born weight {wb[m].sum():.2e}  Born var share {np.sum(wb[m]*eb[m]**2)/np.sum(wb*eb**2):.3f}')
print('per decade: loss share, rms e')
for d in range(-5,-14,-1):
    m=dec==d; print(d, f'{np.sum(w[m]*e[m]**2)/L:.3f}', f'{np.sqrt(np.sum(w[m]*e[m]**2)/w[m].sum()):.3f}', f'big-frac {w[m][np.abs(e[m])>0.5].sum()/w[m].sum():.3f}')
print('--- trained Hm_s1 table: per-decade rms of (r_fit - r*) vs step 0 (|r*|)')
lt=np.load('/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/Hm_s1/out/la_table.npy')
rf=lt-l0; ef=rf-r; cf=np.sum(w*ef)/w.sum(); ef=ef-cf
cr=np.sum(w*rf)/w.sum()
for d in range(-5,-14,-1):
    m=dec==d; ww=w[m]/w[m].sum()
    print(d, f'step0 {np.sqrt(np.sum(ww*e[m]**2)):.4f}  trained {np.sqrt(np.sum(ww*ef[m]**2)):.4f}  rms r_fit {np.sqrt(np.sum(ww*(rf[m]-cr)**2)):.4f}  corr(r_fit,r*) {np.corrcoef(rf[m],r[m])[0,1]:.3f}')
print('total value loss step0',L,'trained',np.sum(w*ef*ef))
