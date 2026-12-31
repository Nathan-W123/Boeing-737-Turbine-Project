from holeinf import *; import os
for lam in(45,30,37,52,20,0,59.1):
    f=f'inf_{lam:g}.npz'
    if not os.path.exists(f):
        t0=time.time(); X,I,n=solve(lam,h=8); np.savez(f,X=X,I=I); print(lam,n,round(time.time()-t0),'s unit peaks %.2f %.2f %.2f'%(peak(I,1,0,0)[0],peak(I,0,1,0)[0],peak(I,0,0,1)[0]),flush=True)
