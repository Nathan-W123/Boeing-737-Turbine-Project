from model import *
import scipy.sparse as sp, scipy.sparse.linalg as sl
GP=1/np.sqrt(3); _x=np.array([-1,1,1,-1]); _y=np.array([-1,-1,1,1])
def axisym(rg,hw,om,p_rim,Tn,E=None,al=None,nu=NU,rho=RHO_D,nz=6,Tref=294.,grade=1.):
    """Q4 axisymmetric half disk (z=0 symmetry), mapped mesh following half width hw(r); B-bar on volumetric part not needed at nu=.28"""
    nr=len(rg); et=1-(1-np.linspace(0,1,nz+1))**grade; Rn=np.repeat(rg,nz+1); Zn=np.outer(hw,et).ravel(); Tnn=np.repeat(Tn,nz+1)
    a=(np.arange(nr-1)[:,None]*(nz+1)+np.arange(nz)).ravel(); con=np.stack([a,a+nz+1,a+nz+2,a+1],1); ne=len(con)
    X=Rn[con]; Z=Zn[con]; Te=Tnn[con]; Ke=np.zeros((ne,8,8)); fe=np.zeros((ne,8)); st=[]
    for gx in(-GP,GP):
        for gy in(-GP,GP):
            N=(1+gx*_x)*(1+gy*_y)/4; dx=_x*(1+gy*_y)/4; dy=_y*(1+gx*_x)/4
            J11,J12,J21,J22=X@dx,Z@dx,X@dy,Z@dy; D=J11*J22-J12*J21
            Nr=(J22[:,None]*dx-J12[:,None]*dy)/D[:,None]; Nz=(-J21[:,None]*dx+J11[:,None]*dy)/D[:,None]; r=X@N; T=Te@N
            Eg=E_disk(T) if E is None else np.full(ne,E); ag=al_disk(T) if al is None else np.full(ne,al)
            B=np.zeros((ne,4,8)); B[:,0,0::2]=Nr; B[:,1,1::2]=Nz; B[:,2,0::2]=N/r[:,None]; B[:,3,0::2]=Nz; B[:,3,1::2]=Nr
            C0=np.array([[1-nu,nu,nu,0],[nu,1-nu,nu,0],[nu,nu,1-nu,0],[0,0,0,(1-2*nu)/2]])/((1+nu)*(1-2*nu)); w=D*r
            CB=np.einsum('ij,ejk->eik',C0,B)*Eg[:,None,None]; Ke+=np.einsum('eji,ejk,e->eik',B,CB,w)
            e0=np.zeros((ne,4)); e0[:,:3]=(ag*(T-Tref))[:,None]
            fe+=np.einsum('eij,ei,e->ej',CB,e0,w); fe[:,0::2]+=(rho*om**2*r*w)[:,None]*N; st.append((CB,e0,Eg,C0))
    dof=np.stack([2*con,2*con+1],2).reshape(ne,8); n=2*len(Rn)
    K=sp.csc_matrix((Ke.ravel(),(np.repeat(dof,8,1).ravel(),np.tile(dof,(1,8)).ravel())),(n,n)); f=np.zeros(n); np.add.at(f,dof,fe)
    rim=np.arange((nr-1)*(nz+1),nr*(nz+1)); dz=np.diff(et)*hw[-1]; q=np.r_[dz,0]/2+np.r_[0,dz]/2; f[2*rim]+=p_rim*rg[-1]*q
    fix=2*np.arange(nr)*(nz+1)+1; free=np.setdiff1d(np.arange(n),fix); u=np.zeros(n); u[free]=sl.spsolve(K[free][:,free],f[free])
    sg=np.mean([np.einsum('eij,ej->ei',CB,u[dof])-Eg[:,None]*np.einsum('ij,ej->ei',C0,e0) for CB,e0,Eg,C0 in st],0)
    s1,s2,s3,t=sg.T; vm=np.sqrt(.5*((s1-s2)**2+(s2-s3)**2+(s3-s1)**2)+3*t*t); return Rn,Zn,con,u,sg/1e6,vm/1e6,Te.mean(1)

def _vm(q): s1,s2,s3,t=np.moveaxis(q,-1,0); return np.sqrt(.5*((s1-s2)**2+(s2-s3)**2+(s3-s1)**2)+3*t*t)
def surface_sf(F,nr,nz,ys,Tb=723.):
    """smallest yield/von Mises over the section, with stresses carried linearly from the element centres to the outer face and to the bore"""
    Rn,Zn,con,u,sg,vm,T=F; q=sg.reshape(nr,nz,4); t=T.reshape(nr,nz); R=Rn[con].mean(1).reshape(nr,nz); Z=Zn[con].mean(1).reshape(nr,nz)
    zs=Zn.reshape(nr+1,nz+1)[:,-1]; zs=(zs[1:]+zs[:-1])/2
    f=((zs-Z[:,-1])/(Z[:,-1]-Z[:,-2]))[:,None]; qs=q[:,-1]+f*(q[:,-1]-q[:,-2]); g=(Rn[0]-R[0])/(R[1]-R[0]); qb=q[0]+g[:,None]*(q[1]-q[0])
    return min((ys(t)/_vm(q)).min(),(ys(t[:,-1])/_vm(qs)).min(),(ys(np.full(nz,Tb))/_vm(qb)).min())
