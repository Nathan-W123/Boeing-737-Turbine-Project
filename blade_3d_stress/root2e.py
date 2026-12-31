"""Flat slice of blade root and disk post together (half pitch, mirror planes), frictionless elastic contact on the flanks.
The air passages are smeared as a softer strip in the middle. Reads the blade's and the disk's round peaks."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,math,sys,numpy as np,gmsh,scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from skfem import *; from skfem.helpers import sym_grad,trace,ddot
W2=(15183*2*math.pi/60)**2; RB,RD=8700e-12,8330e-12; EB,ED,NU=95e3,165.4e3,.28; HALF=math.pi/90
def outline(P,R):
    """polygon P (x half width, z) with one radius per corner -> segments ('l',a,b) / ('a',a,b,centre,index)"""
    seg=[]; cur=P[0]
    for i in range(1,len(P)-1):
        A,B,C=map(np.array,(P[i-1],P[i],P[i+1])); a=(A-B)/np.linalg.norm(A-B); c=(C-B)/np.linalg.norm(C-B); th=math.acos(np.clip(a@c,-1,1))
        if th>math.pi-1e-3: continue
        L=R[i]/math.tan(th/2); s,e=B+a*L,B+c*L; m=(a+c)/np.linalg.norm(a+c); O=B+m*R[i]/math.sin(th/2); seg.append(('l',tuple(cur),tuple(s))); seg.append(('a',tuple(s),tuple(e),tuple(O),i)); cur=tuple(e)
    seg.append(('l',tuple(cur),tuple(P[-1]))); return [s for s in seg if math.dist(s[1],s[2])>1e-6 or s[0]=='a']
def ok(P,R):
    """do the rounds fit on every edge?"""
    n=len(P); T=np.zeros(n)
    for i in range(1,n-1):
        A,B,C=map(np.array,(P[i-1],P[i],P[i+1])); a=(A-B)/np.linalg.norm(A-B); c=(C-B)/np.linalg.norm(C-B); th=math.acos(np.clip(a@c,-1,1)); T[i]=R[i]/math.tan(th/2) if th<math.pi-1e-3 else 0
    return min(math.dist(P[i],P[i+1])-T[i]-T[i+1] for i in range(n-1)),T
def mesh(loops,h,fine,strip=None):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal',0); g=gmsh.model.geo; pts={}; cs=[]
    def pt(p):
        k=(round(p[0],7),round(p[1],7))
        if k not in pts: pts[k]=g.addPoint(k[0],k[1],0)
        return pts[k]
    fl=[]; ff=[]
    for s in loops:
        if s[0]=='a': c=g.addCircleArc(pt(s[1]),pt(s[3]),pt(s[2])); ff.append(c)
        else: c=g.addLine(pt(s[1]),pt(s[2]))
        if s[0]=='f': fl.append((c,math.dist(s[1],s[2]))); ff.append(c)
        cs.append(c)
    g.addPlaneSurface([g.addCurveLoop(cs)]); g.synchronize()
    for c,L in fl: gmsh.model.mesh.setTransfiniteCurve(c,max(4,int(round(L/h)))+1)
    F=gmsh.model.mesh.field; d=F.add('Distance'); F.setNumbers(d,'CurvesList',ff); F.setNumber(d,'Sampling',120); t=F.add('Threshold')
    for k,v in dict(InField=d,SizeMin=h,SizeMax=.7,DistMin=.12,DistMax=3.).items(): F.setNumber(t,k,v)
    F.setAsBackgroundMesh(t)
    for k in('Mesh.MeshSizeExtendFromBoundary','Mesh.MeshSizeFromPoints','Mesh.MeshSizeFromCurvature'): gmsh.option.setNumber(k,0)
    gmsh.model.mesh.generate(2); nt,X,_=gmsh.model.mesh.getNodes(); et,_,en=gmsh.model.mesh.getElements(2); T=np.array(en[list(et).index(2)]).reshape(-1,3).astype(int); gmsh.finalize()
    mp=np.zeros(int(nt.max())+1,int); mp[nt.astype(int)]=np.arange(len(nt)); X=X.reshape(-1,3).T[:2]; T=mp[T].T; u=np.unique(T); re=np.full(X.shape[1],-1); re[u]=np.arange(len(u)); return MeshTri(np.ascontiguousarray(X[:,u]),np.ascontiguousarray(re[T]))
def run(P,R,ptop,h=.09,soft=.47,strip=.99,zb=244.,z0=274.61,Pd=None,Rd=None,keep=False,springs=None,shift=None):
    seg=outline(P,R); top=P[0]; bot=P[-1]; Pd=Pd or P; Rd=Rd or R; segd=outline(Pd,Rd); botd=Pd[-1]
    isfl=lambda s:s[0]=='l' and s[2][0]>s[1][0]+.2 and s[2][1]<s[1][1]-.05
    S=[('f',)+s[1:] if isfl(s) else s for s in seg]; FL=[s for s in S if s[0]=='f']
    mb=mesh(S+[('l',bot,(0.,bot[1])),('l',(0.,bot[1]),(0.,top[1])),('l',(0.,top[1]),top)],h,None)
    # disk half sector: slot wall from the rim down, then the mirror planes
    Sd=[('f',)+s[1:] if isfl(s) else s for s in segd]; D=[]; t2=math.tan(HALF); started=False
    for s in Sd:
        if not started:
            if s[2][1]<z0: D.append(('l',(s[1][0]+(s[2][0]-s[1][0])*(s[1][1]-z0)/(s[1][1]-s[2][1]),z0),s[2])) if s[0]=='l' else D.append(s); started=True
        else: D.append(s)
    a0=D[0][1]; end=(z0*math.sin(HALF),z0*math.cos(HALF)); D=D+([('l',botd,(0.,botd[1]))] if botd[0]>1e-6 else [])+[('l',(0.,botd[1]),(0.,zb)),('l',(0.,zb),(zb*math.sin(HALF),zb*math.cos(HALF))),('l',(zb*math.sin(HALF),zb*math.cos(HALF)),end),('l',end,a0)]
    md=mesh(D,h,None); el=ElementVector(ElementTriP2()); out=[]
    def sys_(m,E,rho,strip_=None):
        b=Basis(m,el,intorder=3); mu,la=E/2/(1+NU),E*NU/(1+NU)/(1-2*NU); f_=lambda x:np.where(np.abs(x[0])<strip,1-soft,1.) if strip_ else np.ones(x.shape[1:])
        # keep the strip only where passages run, all the way through the root
        K=BilinearForm(lambda u,v,q:f_(q.x)*(2*mu*ddot(sym_grad(u),sym_grad(v))+la*trace(sym_grad(u))*trace(sym_grad(v)))).assemble(b); F=LinearForm(lambda v,q:f_(q.x)*rho*W2*(q.x[1]*v[1]+q.x[0]*v[0])).assemble(b); return b,K.tocsr(),F,mu,la
    bb,Kb,Fb,mub,lab=sys_(mb,EB,RB,True); bd,Kd,Fd,mud,lad=sys_(md,ED,RD)
    tf=mb.facets_satisfying(lambda x:abs(x[1]-top[1])<1e-6); tb=FacetBasis(mb,el,facets=tf,intorder=3); w_=lambda x:np.where(np.abs(x[0])<strip,1-soft,1.); Aeff=top[0]-min(strip,top[0])*soft
    Fb=Fb+LinearForm(lambda v,q:w_(q.x)*ptop/2/Aeff*v[1]).assemble(tb)
    if springs:
        A=Kb; ld=[]
        for i,sg in enumerate(FL):
            (a,bz),(c,dz)=sg[1],sg[2]; L=math.hypot(c-a,dz-bz); tx,tz=(c-a)/L,(dz-bz)/L; fc=mb.facets_satisfying(lambda x:(abs((x[0]-a)*tz-(x[1]-bz)*tx)<1e-5)&((x[0]-a)*tx+(x[1]-bz)*tz>-1e-5)&((x[0]-a)*tx+(x[1]-bz)*tz<L+1e-5),boundaries_only=True); q=FacetBasis(mb,el,facets=fc,intorder=4); M=BilinearForm(lambda u,v,_:springs[i]*(u[0]*-tz+u[1]*tx)*(v[0]*-tz+v[1]*tx)).assemble(q); A=A+M; ld.append((M,tx,L))
        D0=bb.get_dofs(mb.facets_satisfying(lambda x:abs(x[0])<1e-9)).all(['u^1']); u=solve(*condense(A,Fb,D=D0)); z_=bb.zeros(); z_[np.concatenate([bb.nodal_dofs[1],bb.facet_dofs[1]])]=1; lobes=[round(float(-(M@u)@z_)*-2/1e3,3) for M,_,_ in ld]
        fb=FacetBasis(mb,el,facets=mb.boundary_facets(),intorder=4); e=np.asarray(sym_grad(fb.interpolate(u))); q=2*mub*e+lab*np.einsum('iikl->kl',e)*np.eye(2)[:,:,None,None]; sz=NU*(q[0,0]+q[1,1]); v=np.sqrt(.5*((q[0,0]-q[1,1])**2+(q[1,1]-sz)**2+(sz-q[0,0])**2)+3*q[0,1]**2); G=np.asarray(fb.global_coordinates()); pk=[]
        for g_ in S:
            if g_[0]!='a': continue
            i=g_[4]; A_,B_,C_=map(np.array,(P[i-1],P[i],P[i+1])); 
            if (B_-A_)[0]*(C_-B_)[1]-(B_-A_)[1]*(C_-B_)[0]<=0: continue
            O,rr=np.array(g_[3]),math.dist(g_[1],g_[3]); d1=np.array(g_[1])-O; d2=np.array(g_[2])-O; tot=math.acos(np.clip(d1@d2/rr/rr,-1,1)); gx,gy=G[0]-O[0],G[1]-O[1]; h_=np.hypot(gx,gy); c1=np.arccos(np.clip((gx*d1[0]+gy*d1[1])/h_/rr,-1,1))/tot; c2=np.arccos(np.clip((gx*d2[0]+gy*d2[1])/h_/rr,-1,1))/tot; k=(abs(h_-rr)<.02)&(c1+c2<1.02)&(c1>.12)&(c2>.12); pk.append((i,round(float(v[k].max()))))
        return dict(lobes=lobes,blade=max(q[1] for q in pk),blade_all=pk)
    nb,nd=bb.N,bd.N; K=sp.block_diag([Kb,Kd]).tolil(); F=np.concatenate([Fb,Fd]); kn=2e6; I=[];Jj=[];V=[]
    def edges(m,b,s):
        (a,bz),(c,dz)=s[1],s[2]; L=math.hypot(c-a,dz-bz); tx,tz=(c-a)/L,(dz-bz)/L; fc=m.facets_satisfying(lambda x:(abs((x[0]-a)*tz-(x[1]-bz)*tx)<1e-5)&((x[0]-a)*tx+(x[1]-bz)*tz>-1e-5)&((x[0]-a)*tx+(x[1]-bz)*tz<L+1e-5),boundaries_only=True); r=[]
        for f in fc:
            n=m.facets[:,f]; p=m.p[:,n]; sc=(p[0]-a)*tx+(p[1]-bz)*tz; o=np.argsort(sc); r.append((sc[o[0]],sc[o[1]],n[o[0]],n[o[1]],f))
        return sorted(r),(-tz,tx),L
    con=[]
    for i,s in enumerate(FL):
        eb,nrm,L=edges(mb,bb,s); ed,_,_=edges(md,bd,s); assert len(eb)==len(ed),(len(eb),len(ed))
        for q,r in zip(eb,ed):
            l=q[1]-q[0]; M=l/30*np.array([[4,-1,2],[-1,4,2],[2,2,16]]); db=[[bb.nodal_dofs[k,q[2]],bb.nodal_dofs[k,q[3]],bb.facet_dofs[k,q[4]]] for k in(0,1)]; dd=[[bd.nodal_dofs[k,r[2]]+nb,bd.nodal_dofs[k,r[3]]+nb,bd.facet_dofs[k,r[4]]+nb] for k in(0,1)]; con.append((i,q[0],q[1],L,db,dd,M,nrm))
    fixb=bb.get_dofs(mb.facets_satisfying(lambda x:abs(x[0])<1e-9)).all(['u^1']); fd1=bd.get_dofs(md.facets_satisfying(lambda x:abs(x[0])<1e-9)).all(['u^1'])+nb; fz=bd.get_dofs(md.facets_satisfying(lambda x:abs(np.hypot(x[0],x[1])-zb)<.02*1 if False else abs(x[1]-zb*(1-(x[0]/zb)**2/2))<.01)).all(['u^2'])+nb
    sf=md.facets_satisfying(lambda x:abs(x[0]*math.cos(HALF)-x[1]*math.sin(HALF))<1e-6); sb=FacetBasis(md,el,facets=sf,intorder=4); n2=(math.cos(HALF),-math.sin(HALF)); Ks=BilinearForm(lambda u,v,_:1e8*(u[0]*n2[0]+u[1]*n2[1])*(v[0]*n2[0]+v[1]*n2[1])).assemble(sb)
    K0=(sp.block_diag([Kb,Kd+Ks])).tocsr(); active=np.ones(len(con),bool); D_=np.concatenate([fixb,fd1,fz])
    for it in range(4):
        I,Jj,V=[],[],[]
        for on,(i,s0,s1,L,db,dd,M,nr) in zip(active,con):
            if not on: continue
            ds=[(db[0],nr[0]),(db[1],nr[1]),(dd[0],-nr[0]),(dd[1],-nr[1])]
            for d1,c1 in ds:
                for d2,c2 in ds:
                    for a in range(3):
                        for b in range(3): I.append(d1[a]); Jj.append(d2[b]); V.append(kn*c1*c2*M[a,b])
        Kc=sp.coo_matrix((V,(I,Jj)),shape=K0.shape).tocsr(); u=solve(*condense(K0+Kc,F,D=D_)); pr=[]
        for (i,s0,s1,L,db,dd,M,nr) in con: gp=np.array([nr[0]*(u[db[0][a]]-u[dd[0][a]])+nr[1]*(u[db[1][a]]-u[dd[1][a]]) for a in range(3)]); pr.append(kn*(gp[0]+gp[1]+4*gp[2])/6)
        pr=np.array(pr); new=pr>0
        if (new==active).all(): break
        active=new
    lob=[]
    for i in range(len(FL)):
        k=[j for j,c in enumerate(con) if c[0]==i]; N=sum(max(pr[j],0)*(con[j][2]-con[j][1]) for j in k); lob.append((round(N*con[k[0]][7][1]*2/1e3,3),round(N/con[k[0]][3])))
    def peaks(m,b,uu,mu,la,concave,strip_):
        fb=FacetBasis(m,el,facets=m.boundary_facets(),intorder=4); e=np.asarray(sym_grad(fb.interpolate(uu))); s=2*mu*e+la*np.einsum('iikl->kl',e)*np.eye(2)[:,:,None,None]; sz=NU*(s[0,0]+s[1,1]); v=np.sqrt(.5*((s[0,0]-s[1,1])**2+(s[1,1]-sz)**2+(sz-s[0,0])**2)+3*s[0,1]**2); G=np.asarray(fb.global_coordinates()); r=[]
        for q in S:
            if q[0]!='a': continue
            O,rr=np.array(q[3]),math.dist(q[1],q[3]); on=(abs(np.hypot(G[0]-O[0],G[1]-O[1])-rr)<.012*max(rr,.5)); a1,a2=[math.atan2(p[1]-O[1],p[0]-O[0]) for p in(q[1],q[2])]; dA=(a2-a1+math.pi)%(2*math.pi)-math.pi; an=((np.arctan2(G[1]-O[1],G[0]-O[0])-a1+math.pi)%(2*math.pi)-math.pi)/dA; k=on&(an>.12)&(an<.88)
            cc=(dA>0)
            if cc==concave and k.any(): j=np.argmax(np.where(k,v,0)); r.append((q[4],round(float(v.ravel()[j])),round(float(G[1].ravel()[j]),2)))
        return r
    ub,ud=u[:nb],u[nb:]; pb=peaks(mb,bb,ub,mub,lab,None,True) if False else None
    # which arcs are concave for the blade: centre lies outside the blade
    def split(m,uu,mu,la,blade,S=S,P=P):
        fb=FacetBasis(m,el,facets=m.boundary_facets(),intorder=4); e=np.asarray(sym_grad(fb.interpolate(uu))); s=2*mu*e+la*np.einsum('iikl->kl',e)*np.eye(2)[:,:,None,None]; sz=NU*(s[0,0]+s[1,1]); v=np.sqrt(.5*((s[0,0]-s[1,1])**2+(s[1,1]-sz)**2+(sz-s[0,0])**2)+3*s[0,1]**2); G=np.asarray(fb.global_coordinates()); r=[]
        for q in S:
            if q[0]!='a': continue
            O,rr=np.array(q[3]),math.dist(q[1],q[3]); i=q[4]; A,B,C=map(np.array,(P[i-1],P[i],P[i+1])); cr=(B-A)[0]*(C-B)[1]-(B-A)[1]*(C-B)[0]; conc=cr>0   # walking down the right side, a left turn is a neck corner
            if conc!=blade: continue
            d1=np.array(q[1])-O; d2=np.array(q[2])-O; tot=math.acos(np.clip(d1@d2/rr/rr,-1,1)); gx,gy=G[0]-O[0],G[1]-O[1]; g_=np.hypot(gx,gy); c1=np.arccos(np.clip((gx*d1[0]+gy*d1[1])/g_/rr,-1,1))/tot; c2=np.arccos(np.clip((gx*d2[0]+gy*d2[1])/g_/rr,-1,1))/tot; k=(abs(g_-rr)<.02)&(c1+c2<1.02)&(c1>.12)&(c2>.12)
            if k.any(): j=int(np.argmax(np.where(k,v,0))); r.append((i,round(float(v.ravel()[j])),[round(float(G[a].ravel()[j]),2) for a in(0,1)],round(rr,2)))
        return r
    B_=split(mb,ub,mub,lab,True); Dk=split(md,ud,mud,lad,False,Sd,Pd); ar=2*float(np.sum([ (x1*y2-x2*y1) for (x1,y1),(x2,y2) in zip(P,P[1:]+[P[0]]) ]))/2 if False else None
    if keep: return mb,bb,ub,mub,lab,md,bd,ud,mud,lad,con,pr
    return dict(blade=max(q[1] for q in B_),disk=max(q[1] for q in Dk),lobes=lob,closed=round(float(active.mean()),2),blade_all=B_,disk_all=Dk,flat=[round(math.dist(s[1],s[2]),2) for s in FL])
def area(P): 
    q=P+[(0.,P[-1][1]),(0.,P[0][1])]; return abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(q,q[1:]+q[:1])))      # both halves
HT=[[0.5,-0.1],[0.5,0.15],[0.625,0.215],[0.625,0.3],[0.41,0.42],[0.41,0.47],[0.525,0.53],[0.525,0.61],[0.3,0.735],[0.3,0.77],[0.41,0.825],[0.41,0.9],[0.24,1]]
if __name__=='__main__':
    import time
    P=[(a*8.24,274.61-b*18.18) for a,b in HT]; R=[.7]*len(P); print('area',round(area(P),1))
    for h in(.15,.09,.05):
        t=time.time(); r=run(P,R,1798.,h=h); print(h,round(time.time()-t,1),'s',r)
