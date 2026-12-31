"""HP turbine search. Every score returned comes from the same full set of checks; designs screened out early score +1000 or 1e6, so they can never beat a checked one."""
import os,sys,json,glob; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
from model import *
def f(x):
    x=np.where(INT,np.round(x),x)
    try: v=evaluate(x)[0]; return float(v) if np.isfinite(v) else 1e6
    except Exception: return 1e6
def de(fun,lo,hi,INT_,seed,NP,gens,starts=(),spread=.05,log=None):
    rng=np.random.default_rng(seed); n=len(lo); X=lo+(hi-lo)*rng.random((NP,n))
    for i in range(NP) if len(starts) else (): 
        X[i]=np.array(starts[i%len(starts)]); 
        if i>=len(starts): X[i]=np.clip(X[i]+rng.normal(size=n)*spread*(hi-lo)*(rng.random(n)<.5),lo,hi)
    y=np.array([fun(x) for x in X]); F=np.full(NP,.5); C=np.full(NP,.9); h=[]
    for g in range(gens):
        p=np.argsort(y)[:max(3,int(NP*(.15 if g<gens*.6 else .08)))]
        for i in range(NP):
            Fi=rng.uniform(.3,.95) if rng.random()<.1 else F[i]; Ci=rng.random() if rng.random()<.1 else C[i]
            a,b=rng.choice(NP,2,replace=False); v=X[i]+Fi*(X[rng.choice(p)]-X[i])+Fi*(X[a]-X[b]); v=np.where(v<lo,(lo+X[i])/2,np.where(v>hi,(hi+X[i])/2,v)); m=rng.random(n)<Ci; m[rng.integers(n)]=True; u=np.where(m,v,X[i]); fu=fun(u)
            if fu<=y[i]: X[i],y[i],F[i],C[i]=u,fu,Fi,Ci
        h.append(float(y.min()))
        if log and g%40==0: print(log,g,round(h[-1],4),round(float(np.median(y)),3),flush=True)
        if g>150 and np.ptp(y)<1e-4: break
    k=np.argmin(y); return X[k],float(y[k]),h
def polish(fun,x,lo,hi,INT_,seed=0,it=3000,s=.02):
    rng=np.random.default_rng(seed); x=np.where(INT_,np.round(x),x); b=fun(x); s0=s
    for k in range(it):
        m=rng.random(len(x))<rng.choice([.08,.25,1]); d=rng.normal(size=len(x))*s*(hi-lo)*m
        d=np.where(INT_,rng.integers(-2,3,len(x)) if rng.random()<.1 else 0,d); u=np.clip(x+d,lo,hi); v=fun(u)
        if v<b: x,b=u,v; s=min(s*1.3,.1)
        else: s=max(s*.985,2e-5) if k%400 else s0
    return x,b
if __name__=='__main__':
    sd,mode,NP,G_=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); st=[]
    if mode=='warm': 
        for q in sys.argv[5:]: st.append(np.clip(np.array(pad(json.load(open(q))['x'])),LO,HI)); [st[-1].__setitem__(NM.index(k),v) for k,v in(('lamh',44.),('zh',.33),('zr',.48),('skf',-15.),('skr',-25.))] if len(json.load(open(q))['x'])<len(V) else None
    x,y,h=de(f,LO,HI,INT,sd,NP,G_,st,log=f'{mode}{sd}'); x2,y2=polish(f,x,LO,HI,INT,sd); x2=np.where(INT,np.round(x2),x2)
    J,g,r=evaluate(x2,True); json.dump(dict(seed=sd,mode=mode,x=list(map(float,x2)),de=y,J=y2,Jfull=float(J),h=h,fails={k:float(v) for k,v in g.items() if v<-1e-3}),open(f'hpt_{mode}{sd}.json','w')); print('done',mode,sd,y,y2,'full',J,{k:round(float(v),4) for k,v in g.items() if v<0},flush=True)
