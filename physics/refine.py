"""second optimiser on each independent seed"""
import sys; from search import *; from cmaes import refine
if __name__=='__main__':
    q=sys.argv[1]; d=json.load(open(q)); bx,b,h=refine(f,np.array(d['x']),LO,HI,INT,int(d['seed']),log=q); J,g,r=evaluate(bx,True); d.update(x=list(map(float,bx)),J=b,Jfull=float(J),h2=h,fails={k:float(v) for k,v in g.items() if v<-1e-3}); json.dump(d,open(q.replace('.json','_ref.json'),'w')); print('refined',q,b,J,d['fails'],flush=True)
