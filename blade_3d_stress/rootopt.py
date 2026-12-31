import sys,math,json,time,numpy as np
sys.path.insert(0,'/home/claude/cad-9c50'); from root2e import run,area,ok
from scipy.optimize import minimize
Z0,H=274.61,18.18; rad=math.radians
def shape(x):
    """n1 top neck half width, t taper per neck, al flank angle below level, be underside angle, fl flat contact, rn neck round, rl lobe round, toe half width"""
    n1,t,al,be,fl,rn,rl,toe,rn1=x[:9]; T=lambda a:math.tan(rad((90-a)/2));  land=rl*(T(al)+T(be))+.04; neck=rn*(T(al)+T(be))+.04
    n=[n1,n1-t,n1-2*t]; P=[]; R=[]; hs=[]; z=0.; Q=[]
    for i in range(3):
        rt=rn1 if i==0 else rn; F=fl+rt*T(al)+rl*T(al); Q.append((n[i],z,rt)); xo=n[i]+F*math.cos(rad(al)); z-=F*math.sin(rad(al)); Q.append((xo,z,rl)); z-=land; Q.append((xo,z,rl))
        if i<2: z-=(xo-n[i+1])*math.tan(rad(be)); Q.append((n[i+1],z,rn)); z-=neck
    zz=z; e1=H-(-zz)-(Q[-1][0]-toe)*math.tan(rad(be))
    P=[(n1,Z0+1.82)]+[(a,Z0-e1+b) for a,b,_ in Q]+[(toe,Z0-H)]; R=[0]+[c for *_,c in Q]+[0]; return P,R,e1
def slot(P,R,rb=2.4,zb_=253.9):
    xo=P[-2][0]; rb=min(rb,xo-.3,(P[-3][1]-zb_)*.6); return P[:-2]+[(xo,zb_),(0.,zb_)],R[:-2]+[rb,0]
BEST=[9e9,None]
def cost(x,Amax,show=False,h=.14):
    P,R,e1=shape(x); pen=0; n3=x[0]-2*x[1]; m,_=ok(P,R)
    A=area(P); pen+=max(0,(A-Amax)/Amax)*30+max(0,2.5-e1)*2+max(0,2.25-n3)*3+max(0,-m)*20+max(0,x[7]-(P[-2][0]-.5))*3+max(0,1.2-x[7])*3+max(0,.7-x[4])*10+max(0,x[4]-1.6)*5
    pen+=sum(max(0,lo-v)*k+max(0,v-hi)*k for v,lo,hi,k in((x[2],30,58,.3),(x[3],25,62,.3),(x[5],.4,3,5),(x[8],.4,4,5),(x[6],.4,3,5),(x[1],0,1.6,5)))
    post=min(p[1]*math.tan(math.pi/90)-p[0] for p in P[1:]); pen+=max(0,3.4-post)*3
    if m<-.02 or e1<1 or n3<1.4 or post<2: return 9+pen
    try: Pd,Rd=slot(P,R); r=run(P,R,1798.,h=h,Pd=Pd,Rd=Rd)
    except Exception as e: return 9+pen
    pr=max(q[1] for q in r['lobes']); J=max(r['blade']/480,r['disk']/810,pr/760)+pen+.2*r['blade']/480+.05*r['disk']/810
    if J<BEST[0] and len(sys.argv)>3: BEST[0]=J; json.dump(dict(J=round(J,4),x=[float(q) for q in x],area=float(A),blade=r['blade'],disk=r['disk'],press=[int(q[1]) for q in r['lobes']]),open(f'/home/claude/cad-9c50/robest_{sys.argv[1]}_{sys.argv[2]}.json','w'))
    if show: print(dict(x=[round(float(q),3) for q in x],area=round(A,1),e1=round(e1,2),post=round(post,2),blade=r['blade'],disk=r['disk'],lobes=[(float(a),b) for a,b in r['lobes']],flat=r['flat'],closed=r['closed'],blade_all=[(q[0],q[1]) for q in r['blade_all']],disk_all=[(q[0],q[1]) for q in r['disk_all']],pen=round(pen,3),J=round(J,4)),flush=True)
    return J
if __name__=='__main__':
    Amax=float(sys.argv[1]); seed=int(sys.argv[2]); rng=np.random.default_rng(seed); t=time.time(); lo=np.array([3.8,.5,40,34,.85,1.,.9,1.3,1.2]); hi=np.array([5.0,1.1,54,50,1.2,1.7,1.7,2.4,2.4]); best=[]
    warm=json.load(open(sys.argv[4]))['x'] if len(sys.argv)>4 else None
    if warm: best=[(cost(np.array(warm),Amax),np.array(warm))]
    while not warm and time.time()-t<float(sys.argv[3])*.45:
        x=lo+(hi-lo)*rng.random(9); P,R,e1=shape(x)
        if e1<2.0 or area(P)>Amax*1.06 or x[0]-2*x[1]<2.1 or ok(P,R)[0]<0: continue
        best.append((cost(x,Amax),x)); 
    best.sort(key=lambda q:q[0]); x=best[0][1]; print('random',len(best),round(best[0][0],3),flush=True)
    r=minimize(cost,x,args=(Amax,),method='Nelder-Mead',options=dict(initial_simplex=np.array([x]+[x+np.eye(9)[i]*(hi-lo)[i]*.12 for i in range(9)]),maxfev=int(float(sys.argv[3])*.55/.45),xatol=1e-3,fatol=1e-3)); cost(r.x,Amax,True,.07); json.dump(list(map(float,r.x)),open(f'/home/claude/cad-9c50/ro_{int(Amax)}_{seed}.json','w'))
