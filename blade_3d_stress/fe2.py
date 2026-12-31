"""Spin-load finite-element check of the drawn blade (STEP -> gmsh tets, quadratic -> scikit-fem).
Real body force of spin, fir-tree load flanks held, no gas load, no heat. Linear; option for spin stiffening."""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,math,time,numpy as np,gmsh,argparse
from skfem import *; from skfem.helpers import sym_grad,trace,ddot,grad
import pyamg
from scipy.sparse.linalg import cg
def mesh(step,h,hroot,hhole,r_plat,d_hole,hslot=None,hfoot=None):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal',0); gmsh.option.setNumber('General.NumThreads',1)
    gmsh.model.occ.importShapes(step); gmsh.model.occ.synchronize()
    cyl=[]; slot=[]; foot=[]
    for _,t in gmsh.model.getEntities(2):
        x0,y0,z0,x1,y1,z1=gmsh.model.getBoundingBox(2,t); dg=max(x1-x0,y1-y0,z1-z0)
        if z0>r_plat+.5 and dg<11 and gmsh.model.occ.getMass(2,t)<34 and gmsh.model.getType(2,t) not in('Cylinder','Plane'): slot.append(t); continue
        if z0>r_plat-1.6 and z1<r_plat+2.7 and gmsh.model.getType(2,t)!='Plane': foot.append(t); continue
        if z0>r_plat+.5 and dg<6 and gmsh.model.occ.getMass(2,t)<14: cyl.append((t,gmsh.model.getType(2,t),round(gmsh.model.occ.getMass(2,t),2),[round((a+b)/2,2) for a,b in((x0,x1),(y0,y1),(z0,z1))]))
    F=gmsh.model.mesh.field; o=[]
    b=F.add('Box'); 
    for k,v in dict(VIn=h,VOut=hroot,XMin=-60,XMax=60,YMin=-60,YMax=60,ZMin=r_plat-13,ZMax=1e3,Thickness=6).items(): F.setNumber(b,k,v)
    o.append(b)
    if cyl and hhole:
        cv=sorted({abs(c) for t,*_ in cyl for _,c in gmsh.model.getBoundary([(2,t)],oriented=False)}); d=F.add('Distance'); F.setNumbers(d,'CurvesList',cv); F.setNumbers(d,'SurfacesList',[c[0] for c in cyl]); F.setNumber(d,'Sampling',40)
        t=F.add('Threshold'); 
        for k,v in dict(InField=d,SizeMin=hhole,SizeMax=h,DistMin=.18,DistMax=2.6).items(): F.setNumber(t,k,v)
        o.append(t)
    for grp,hs,dm in((slot,hslot,2.2),(foot,hfoot,3.)):
        if grp and hs:
            d=F.add('Distance'); F.setNumbers(d,'SurfacesList',grp); F.setNumber(d,'Sampling',40); t=F.add('Threshold')
            for k,v in dict(InField=d,SizeMin=hs,SizeMax=h,DistMin=.15,DistMax=dm).items(): F.setNumber(t,k,v)
            o.append(t)
    m=F.add('Min'); F.setNumbers(m,'FieldsList',o); F.setAsBackgroundMesh(m)
    for k,v in {'Mesh.MeshSizeExtendFromBoundary':0,'Mesh.MeshSizeFromPoints':0,'Mesh.MeshSizeFromCurvature':8,'Mesh.MeshSizeMin':min(hhole or .5,hslot or .5,hfoot or .5,.45),'Mesh.MeshSizeMax':hroot,'Mesh.Algorithm3D':1,'Mesh.Optimize':1}.items(): gmsh.option.setNumber(k,v)
    gmsh.model.mesh.generate(3); nt,xyz,_=gmsh.model.mesh.getNodes(); et,_,en=gmsh.model.mesh.getElements(3); T=np.array(en[list(et).index(4)]).reshape(-1,4)
    mp=np.zeros(int(nt.max())+1,int); mp[nt.astype(int)]=np.arange(len(nt)); X=xyz.reshape(-1,3).T; T=mp[T.astype(int)].T
    print('surfaces: holes',len(cyl),'slots',len(slot),'foot',len(foot),'tets',T.shape[1],file=sys.stderr,flush=True)
    hf=np.concatenate([gmsh.model.mesh.getNodes(2,c[0],True)[0] for c in cyl]).astype(int) if cyl else np.zeros(0,int)
    hn=np.zeros(X.shape[1],bool); hn[mp[hf]]=True
    gmsh.finalize(); u_=np.unique(T); re=np.full(X.shape[1],-1); re[u_]=np.arange(len(u_))
    return MeshTet(np.ascontiguousarray(X[:,u_]),np.ascontiguousarray(re[T])),cyl,hn[u_]
def solve(m,J,rpm,E,nu,rho,stiff):
    R=J['root']; ib=Basis(m,ElementVector(ElementTetP2()),intorder=2); mu,la=E/2/(1+nu),E*nu/(1+nu)/(1-2*nu); w=rpm*2*math.pi/60
    K=BilinearForm(lambda u,v,_:2*mu*ddot(sym_grad(u),sym_grad(v))+la*trace(sym_grad(u))*trace(sym_grad(v))).assemble(ib)
    f=LinearForm(lambda v,q:rho*w*w*(q.x[2]*v[2]+q.x[0]*v[0])).assemble(ib)
    n0,rr,hh=R['neck_width'],R['r_neck'],R['height']; segs=[((.5,.15),(.625,.215)),((.41,.47),(.525,.53)),((.3,.77),(.41,.825))]
    def on(x):
        o=np.zeros(x.shape[1],bool)
        for (a,b),(c,d) in segs:
            t=(abs(x[0])/n0-a)/(c-a); zz=rr-hh*(b+(d-b)*t); o|=(t>.12)&(t<.88)&(abs(x[2]-zz)<.12)
        return o
    F=m.facets_satisfying(on,boundaries_only=True); D=ib.get_dofs(F)
    p=ib.doflocs; c=np.zeros(ib.N,int)
    for k in range(3): c[np.concatenate([ib.nodal_dofs[k],ib.edge_dofs[k]])]=k
    N=np.zeros((ib.N,6)); x,y,z=p
    for k in range(3): N[c==k,k]=1
    N[c==0,3]=-y[c==0]; N[c==1,3]=x[c==1]; N[c==1,4]=-z[c==1]; N[c==2,4]=y[c==2]; N[c==0,5]=z[c==0]; N[c==2,5]=-x[c==2]
    def lin(KK,x00=None):
        A,b,x0,I=condense(KK,f,D=D); ml=pyamg.smoothed_aggregation_solver(A.tocsr(),B=N[I],max_coarse=300); s,info=cg(A,b,x0=None if x00 is None else x00[I],M=ml.aspreconditioner(),rtol=1e-6,maxiter=900); u=x0.copy(); u[I]=s; return u,info
    u,info=lin(K)
    I3=np.eye(3)[:,:,None,None]
    sig=lambda ui:2*mu*np.asarray(sym_grad(ui))+la*np.asarray(trace(sym_grad(ui)))*I3
    for _ in range(stiff):   # tension stiffens the blade against bending, and the pull follows the bent shape
        s0=sig(ib.interpolate(u)); s0b=s0
        Kg=BilinearForm(lambda a,b,q:np.einsum('ij...,ki...,kj...->...',q['s'],np.asarray(grad(a)),np.asarray(grad(b)))-rho*w*w*(a[0]*b[0]+a[2]*b[2])).assemble(ib,s=s0b)
        u,info=lin(K+Kg,u)
    return ib,u,info,len(F),sig,w
def vm(S):
    hyd=np.einsum('iikl->kl',S)/3; d=S-hyd*np.eye(3)[:,:,None,None]; return np.sqrt(1.5*np.einsum('ijkl,ijkl->kl',d,d))
def run(a):
    J=json.load(open(a.ep))['hpt']; t0=time.time(); m,cyl,hn=mesh(a.step,a.h,a.hroot,a.hhole,J['r_hub'],a.d)
    ib,u,info,nf,sig,w=solve(m,J,a.rpm,a.E,a.nu,a.rho,a.stiff); ui=ib.interpolate(u); S=sig(ui); V=vm(S); G=np.asarray(ib.global_coordinates()); dx=ib.dx
    vv=dx.sum(1); ve=(V*dx).sum(1)/vv; zc=G[2].mean(1); q=(zc>J['r_hub']+3)&(zc<J['r_tip']); o=np.argsort(ve[q]); cw=np.cumsum(vv[q][o])/vv[q].sum(); pc=lambda p:round(float(ve[q][o][np.searchsorted(cw,p)]))
    # stress on the skin itself, not at points inside the elements
    bf=m.boundary_facets(); mid=m.p[:,m.facets[:,bf]].mean(1); af=bf[(mid[2]>J['r_hub']+2.5)]
    fb=ib.boundary(af); uf=fb.interpolate(u); SF=sig(uf); VF=vm(SF); GF=np.asarray(fb.global_coordinates()); top=VF.max(1); k=int(np.argmax(top)); kq=int(np.argmax(VF[k]))
    out=dict(step=a.step,h_airfoil=a.h,h_hole=a.hhole,stiffening_passes=a.stiff,cg_info=int(info),tets=int(m.t.shape[1]),dof=int(ib.N),flank_facets=nf,mass_g=round(float(vv.sum()*a.rho*1e6),2),pull_kN=round(float(a.rho*w*w*(G[2]*dx).sum()/1e3),2),max_disp_mm=round(float(np.sqrt((u[ib.nodal_dofs]**2).sum(0)).max()),3),
      airfoil_p50=pc(.5),airfoil_p99=pc(.99),airfoil_p999=pc(.999),inside_peak=round(float(ve[q].max())),skin_peak=round(float(top[k])),skin_peak_at=[round(float(GF[i][k,kq]),2) for i in range(3)],holes=len(cyl),seconds=round(time.time()-t0))
    for fr in(.1,.25,.35,.5,.75):
        zq=J['r_hub']+fr*(J['r_tip']-J['r_hub']); s=abs(zc-zq)<.9; out[f'mean_radial_{int(fr*100)}pct']=round(float((S[2,2]*dx)[s].sum()/dx[s].sum()))
    H=[]
    fm=GF.mean(2)
    for t,ty,ar,c in cyl:
        near=np.linalg.norm(fm-np.array(c)[:,None],axis=0)<2.2; H.append(dict(type=ty,area=ar,centre=c,peak=round(float(top[near].max())) if near.any() else None))
    out['by_hole']=sorted(H,key=lambda q:(q['centre'][1],q['centre'][2]))
    if a.probe:   # stress at given skin points, for a blade drawn without holes
        P=json.load(open(a.probe)); out['probe']=[dict(at=p,vm=round(float(VF.mean(1)[np.argsort(np.linalg.norm(fm-np.array(p)[:,None],axis=0))[:4]].mean())),radial=round(float(SF[2,2].mean(1)[np.argsort(np.linalg.norm(fm-np.array(p)[:,None],axis=0))[:4]].mean()))) for p in P]
    if a.mouths:   # where round each hole does the worst stress sit: share of wall depth, and clock angle round the hole
        M=json.load(open(a.mouths)); ax=[]
        for h in M:
            e,i=np.array(h['mouth']),np.array(h['in_']); d=(e-i)/np.linalg.norm(e-i); N=np.array(h['n']); r=GF.reshape(3,-1)-e[:,None]; t=d@r; rad=np.linalg.norm(r-d[:,None]*t,axis=0); sel=(rad<h['r']*1.06)&(t<h['r']*4)&(t>-np.linalg.norm(e-i)*1.1)
            if not sel.any(): continue
            w=VF.reshape(-1)[sel]; k0=int(np.argmax(w)); q=r[:,sel][:,k0]; tk=np.array([0,0,1.])-d*d[2]; tk/=np.linalg.norm(tk); b=np.cross(d,tk); c=q-d*(d@q); s1=np.linalg.eigvalsh(SF.reshape(3,3,-1)[:,:,sel][:,:,k0])
            ax.append(dict(hole=h['name'],peak=round(float(w[k0])),depth_mm=round(float(-(N@q)),2),clock_deg_from_top=round(float(np.degrees(np.arctan2(b@c,tk@c)))),principal=[round(float(v)) for v in s1]))
        out['mouths']=ax
    if a.save: np.savez_compressed(a.save,p=m.p,f=m.facets[:,bf],fa=m.facets[:,af],top=VF.mean(1),u=u[ib.nodal_dofs],zz=SF[2,2].mean(1))
    return out
if __name__=='__main__':
    q=argparse.ArgumentParser(); q.add_argument('step'); q.add_argument('--ep',default='/home/claude/phys-9c50/engine_params.json')
    for n,v in dict(h=1.4,hroot=2.2,hhole=.25,d=.7,rpm=15183.,E=95e3,nu=.28,rho=8700e-12).items(): q.add_argument('--'+n,type=float,default=v)
    q.add_argument('--stiff',type=int,default=0); q.add_argument('--save'); q.add_argument('--probe'); q.add_argument('--mouths'); a=q.parse_args(); print(json.dumps(run(a)))
