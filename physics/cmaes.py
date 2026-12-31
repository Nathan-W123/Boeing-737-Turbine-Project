"""Second, different optimiser (CMA-ES, restarted) used to refine each independent DE seed. Same scoring function."""
import os,sys,json; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,cma,warnings; warnings.filterwarnings('ignore')
def refine(fun,x,lo,hi,INT_,seed,evals=(9000,7000,5000),sig=(.06,.03,.015),log=None):
    z=(np.array(x)-lo)/(hi-lo); b=fun(x); bx=np.array(x); hist=[]
    for e,s in zip(evals,sig):
        o=dict(bounds=[0,1],seed=seed+1,maxfevals=e,verbose=-9,popsize=26,CMA_stds=np.where(INT_,2.,1.),tolfun=1e-5,tolx=1e-7)
        es=cma.CMAEvolutionStrategy(np.clip((bx-lo)/(hi-lo),1e-6,1-1e-6),s,o)
        while not es.stop():
            Z=es.ask(); X=[lo+np.clip(q,0,1)*(hi-lo) for q in Z]; X=[np.where(INT_,np.round(q),q) for q in X]; v=[fun(q) for q in X]; es.tell(Z,v); k=int(np.argmin(v))
            if v[k]<b: b,bx=v[k],X[k]
            hist.append(b)
        if log: print(log,'cma',s,round(b,4),flush=True)
    return bx,b,hist
if __name__=='__main__':
    from search import *; import search
    x=np.array(json.load(open(sys.argv[1]))['x']); print('start',f(x)); bx,b,h=refine(f,x,LO,HI,INT,1,log='t'); print(b)
