"""Whole-engine search on a fixed HP turbine. No early screening: every score comes from every check; an impossible layout scores 1e6."""
import os,sys,json; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
from engine import *; import search
def make(hx):
    H=hpt_iface(hx)
    def fe(x):
        try: v=engine(x,H)[0]; return float(v) if np.isfinite(v) else 1e6
        except Exception: return 1e6
    return H,fe
if __name__=='__main__':
    hf,sd,mode,NP,G_=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); H,fe=make(json.load(open(hf))['x']); I0=np.zeros(len(EN),bool)
    st=[np.clip((lambda v:np.array(list(v)+[.07,1.,1.][len(v)-30:]))(json.load(open(q))['x']),ELO,EHI) for q in sys.argv[6:]] if mode=='warm' else []
    x,y,h=search.de(fe,ELO,EHI,I0,sd,NP,G_,st,log=f'{mode}{sd}'); x2,y2=search.polish(fe,x,ELO,EHI,I0,sd,2500); J,g,r=engine(x2,H,True)
    json.dump(dict(seed=sd,mode=mode,hpt=hf,x=list(map(float,x2)),de=y,J=y2,h=h,fails={k:float(v) for k,v in g.items() if v<-1e-3}),open(f'eng_{mode}{sd}.json','w')); print('done',mode,sd,y,y2,{k:round(float(v),4) for k,v in g.items() if v<-1e-3},flush=True)
