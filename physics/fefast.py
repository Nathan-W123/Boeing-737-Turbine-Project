"""Same Q4 axisymmetric element as fe2d.axisym, assembled in one pass into a banded matrix; about ten times faster. Checked against fe2d in fefast.__main__"""
import numpy as np
from scipy.linalg import solveh_banded
from model import E_disk,al_disk,NU,RHO_D
_g=1/np.sqrt(3); _x=np.array([-1,1,1,-1.]); _y=np.array([-1,-1,1,1.]); _G=[(a,b) for a in(-_g,_g) for b in(-_g,_g)]
N_=np.array([(1+a*_x)*(1+b*_y)/4 for a,b in _G]); DX=np.array([_x*(1+b*_y)/4 for a,b in _G]); DY=np.array([_y*(1+a*_x)/4 for a,b in _G]); _c={}
def topo(nr,nz):
    if (nr,nz) not in _c:
        a=(np.arange(nr)[:,None]*(nz+1)+np.arange(nz)).ravel(); con=np.stack([a,a+nz+1,a+nz+2,a+1],1); dof=np.stack([2*con,2*con+1],2).reshape(len(con),8)
        I=np.repeat(dof,8,1).reshape(len(con),8,8); J=np.tile(dof,(1,8)).reshape(len(con),8,8); n=2*(nr+1)*(nz+1); bw=2*(nz+2)+1; m=I>=J; fx=2*np.arange(nr+1)*(nz+1)+1; bad=np.zeros(n,bool); bad[fx]=True
        m&=~(bad[I]|bad[J]); _c[nr,nz]=(con,dof,m,((I-J)*n+J)[m],n,bw,fx)
    return _c[nr,nz]
def axisym(rg,hw,om,p_rim,Tn,E=None,al=None,nu=NU,rho=RHO_D,nz=6,Tref=294.,grade=1.):
    nr=len(rg)-1; con,dof,m,flat,n,bw,fx=topo(nr,nz); et=1-(1-np.linspace(0,1,nz+1))**grade; Rn=np.repeat(rg,nz+1); Zn=np.outer(hw,et).ravel(); X,Z,Te=Rn[con],Zn[con],np.repeat(Tn,nz+1)[con]
    J11,J12,J21,J22=DX@X.T,DX@Z.T,DY@X.T,DY@Z.T; D=J11*J22-J12*J21; r=N_@X.T; T=N_@Te.T
    Nr=(J22[...,None]*DX[:,None]-J12[...,None]*DY[:,None])/D[...,None]; Nz=(-J21[...,None]*DX[:,None]+J11[...,None]*DY[:,None])/D[...,None]; H=N_[:,None]/r[...,None]
    Eg=E_disk(T) if E is None else np.full(T.shape,float(E)); ag=al_disk(T) if al is None else np.full(T.shape,float(al)); k=Eg/((1+nu)*(1-2*nu)); c1,c2,g=k*(1-nu),k*nu,k*(1-2*nu)/2; w=D*r
    f=lambda a,b,c:np.einsum('gea,geb->eab',a*(c*w)[...,None],b); K=np.empty((len(con),8,8)); S=Nr+H
    K[:,0::2,0::2]=f(Nr,Nr,c1)+f(H,H,c1)+f(Nr,H,c2)+f(H,Nr,c2)+f(Nz,Nz,g); q=f(S,Nz,c2)+f(Nz,Nr,g); K[:,0::2,1::2]=q; K[:,1::2,0::2]=np.swapaxes(q,1,2); K[:,1::2,1::2]=f(Nz,Nz,c1)+f(Nr,Nr,g)
    e0=ag*(T-Tref); st=(c1+2*c2)*e0*w; fe=np.empty((len(con),8)); fe[:,0::2]=(st[...,None]*S).sum(0)+((rho*om**2*r*w)[...,None]*N_[:,None]).sum(0); fe[:,1::2]=(st[...,None]*Nz).sum(0)
    B=np.bincount(flat,K[m],minlength=(bw+1)*n).reshape(bw+1,n); F=np.bincount(dof.ravel(),fe.ravel(),minlength=n)
    dz=np.diff(et)*hw[-1]; F[2*np.arange(nr*(nz+1),(nr+1)*(nz+1))]+=p_rim*rg[-1]*(np.r_[dz,0]+np.r_[0,dz])/2; F[fx]=0; B[0,fx]=1
    u=solveh_banded(B,F,lower=True,check_finite=False,overwrite_ab=True,overwrite_b=True); ue=u[dof]; ur,uz=ue[:,0::2],ue[:,1::2]
    er=np.einsum('gea,ea->ge',Nr,ur)-e0; ez=np.einsum('gea,ea->ge',Nz,uz)-e0; eh=np.einsum('gea,ea->ge',H,ur)-e0; gm=np.einsum('gea,ea->ge',Nz,ur)+np.einsum('gea,ea->ge',Nr,uz)
    sg=np.stack([(c1*er+c2*(ez+eh)).mean(0),(c1*ez+c2*(er+eh)).mean(0),(c1*eh+c2*(er+ez)).mean(0),(g*gm).mean(0)],1); s1,s2,s3,t=sg.T; vm=np.sqrt(.5*((s1-s2)**2+(s2-s3)**2+(s3-s1)**2)+3*t*t)
    return Rn,Zn,con,u,sg/1e6,vm/1e6,Te.mean(1)
if __name__=='__main__':
    import fe2d,time; from model import *; import json
    r=evaluate(np.array(pad(json.load(open('old4/opt_1.json'))['x'])),True)[2]; d=r['dp']; r2=rgrid(d,70); hw=disk_profile(d,r2)/2; Tn=np.linspace(723,893,71); a=(r2,hw,1590.,r['prim']*1e6,Tn)
    p=fe2d.axisym(*a,nz=8,grade=1.6); q=axisym(*a,nz=8,grade=1.6); print('largest stress difference (MPa)',np.abs(p[4]-q[4]).max(),'of',q[5].max())
    t=time.time(); [axisym(*a,nz=8,grade=1.6) for _ in range(50)]; print('ms',(time.time()-t)*20); t=time.time(); [fe2d.axisym(*a,nz=8,grade=1.6) for _ in range(20)]; print('old ms',(time.time()-t)*50)
