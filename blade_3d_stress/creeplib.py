"""Creep rule of the physics side, for any stress, place and temperature share"""
import sys,os,json,math,numpy as np
_c=os.getcwd(); os.chdir('/home/claude/phys-9c50'); sys.path.insert(0,'/home/claude/phys-9c50')
from model import *
_x=np.array(json.load(open('hpt_best.json'))['x']); d=dict(zip(NM,_x)); J_,g_,r=evaluate(_x,True); os.chdir(_c)
def temps(zf,F=1.):
    """metal temperature (K) in each mission leg at span share zf; F is the share of (hub metal - cooling air) that is left at the place (1 = airfoil skin)"""
    U,Vt2,th=r['U'],r['Vt2'],r['theta']; prof=50-250*(zf-.6)**2/.36; o=[]
    for n,hrs,nr,a,b in MISS:
        t41=cycle(d['cool'],a,b)[2]; Tr=t41-U*nr*(2*Vt2*nr-U*nr)/2/CPG+prof; Tc=T3+b+10; T=Tr-th*(Tr-Tc); o.append((n,hrs,nr,Tc+(T-Tc)*F,Tc,T))
    return o
def life(s,zf,F=1.): return NFL/sum(NFL*h/float(rupture_h(s*(nr/1.05)**2,T)) for _,h,nr,T,_,_ in temps(zf,F))
def allow(zf,F=1.,need=60000):
    lo,hi=50.,1500.
    for _ in range(50):
        m=(lo+hi)/2
        if life(m,zf,F)>need: lo=m
        else: hi=m
    return lo
if __name__=='__main__':
    print('allowed peak MPa for 60,000 flights by span:',{v:round(allow(v)) for v in(.03,.1,.2,.26,.3,.34,.4,.45,.5,.57,.65,.73,.8,.88,.92)}); print('metal C at take-off leg',{v:[round(t[3]-273) for t in temps(v)] for v in(.03,.26,.4,.57,.8)},[t[0] for t in temps(.4)],'air C',[round(t[4]-273) for t in temps(.4)])
    b=json.load(open('/home/claude/cad-9c50/h3b.json')); R=json.load(open('/home/claude/cad-9c50/rows3.json')); X=json.load(open('/home/claude/cad-9c50/exits3.json'))
    for n,vs,f in(('back_row',R[0]['v'],'back_row_%d'),('hollow_row',R[1]['v'],'hollow_row_%d'),('slot',X['v'],'slot_%d')):
        print(n,[(round(v,2),max(b[c][f%(i+1)]['peak'] for c in('spin','spin_gas')),round(allow(v)),round(life(max(b[c][f%(i+1)]['peak'] for c in('spin','spin_gas')),v))) for i,v in enumerate(vs)])
