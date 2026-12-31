"""Finite-element check of the drawn blade under spin and gas force. One mesh, two unit loads, results added up.
STEP -> gmsh quadratic tets -> scikit-fem; true body force of spin; six fir-tree load flanks held; linear; no heat."""
import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys,json,math,time,numpy as np,argparse
from skfem import *; from skfem.helpers import sym_grad,trace,ddot
import pyamg; from scipy.sparse.linalg import cg
sys.path.insert(0,'/home/claude/cad-9c50'); from fe2 import mesh,vm
def main(a):
    P=json.load(open(a.ep)); J=P['hpt']; t0=time.time(); m,cyl,hn=mesh(a.step,a.h,a.hroot,a.hhole,J['r_hub'],a.d,a.hslot,a.hfoot); R=J['root']
    E,nu,rho=a.E,a.nu,a.rho; ib=Basis(m,ElementVector(ElementTetP2()),intorder=2); mu,la=E/2/(1+nu),E*nu/(1+nu)/(1-2*nu); w=a.rpm*2*math.pi/60; G=np.asarray(ib.global_coordinates()); dx=ib.dx
    K=BilinearForm(lambda u,v,_:2*mu*ddot(sym_grad(u),sym_grad(v))+la*trace(sym_grad(u))*trace(sym_grad(v))).assemble(ib)
    fs=LinearForm(lambda v,q:rho*w*w*(q.x[2]*v[2]+q.x[0]*v[0])).assemble(ib)
    L=J.get('loads',{}); Ft,Fa=L.get('gas_force_tangential_N_per_mm',0),L.get('gas_force_axial_N_per_mm',0); z0,z1=J['r_hub'],J['r_tip']
    ed=np.linspace(z0+1.5,z1,24); vol,_=np.histogram(G[2].ravel(),ed,weights=dx.ravel()); Az=vol/np.diff(ed); zc=(ed[1:]+ed[:-1])/2
    ar=lambda z:np.interp(z,zc,Az); on_=lambda z:((z>z0)&(z<z1))/ar(z)
    fg=LinearForm(lambda v,q:on_(q.x[2])*(Ft*v[0]+Fa*v[1])).assemble(ib)
    n0,rr,hh=R['neck_width'],R['r_neck'],R['height']; segs=[((.5,.15),(.625,.215)),((.41,.47),(.525,.53)),((.3,.77),(.41,.825))]
    def on(x):
        o=np.zeros(x.shape[1],bool)
        for (p,b),(c,d) in segs:
            t=(abs(x[0])/n0-p)/(c-p); zz=rr-hh*(b+(d-b)*t); o|=(t>.12)&(t<.88)&(abs(x[2]-zz)<.12)
        return o
    F=m.facets_satisfying(on,boundaries_only=True); D=ib.get_dofs(F); c=np.zeros(ib.N,int)
    for k in range(3): c[np.concatenate([ib.nodal_dofs[k],ib.edge_dofs[k]])]=k
    x,y,z=ib.doflocs; N=np.zeros((ib.N,6))
    for k in range(3): N[c==k,k]=1
    N[c==0,3]=-y[c==0]; N[c==1,3]=x[c==1]; N[c==1,4]=-z[c==1]; N[c==2,4]=y[c==2]; N[c==0,5]=z[c==0]; N[c==2,5]=-x[c==2]
    A,b,x0,I=condense(K,fs,D=D); ml=pyamg.smoothed_aggregation_solver(A.tocsr(),B=N[I],max_coarse=300); M=ml.aspreconditioner(); U={}
    for n,f in(('spin',fs),('gas',fg)):
        s,info=cg(A,f[I],M=M,rtol=1e-6,maxiter=900); u=np.zeros(ib.N); u[I]=s; U[n]=u; assert info==0,(n,info)
    if a.save: np.savez(a.save+'_sol.npz',p=m.p,t=m.t,spin=U['spin'].astype(np.float32),gas=U['gas'].astype(np.float32))
    bf=m.boundary_facets(); mid=m.p[:,m.facets[:,bf]].mean(1); af=bf[mid[2]>z0+2.5]; fb=ib.boundary(af); GF=np.asarray(fb.global_coordinates()); fm=GF.mean(2)
    def sig(bs,u): e=np.asarray(sym_grad(bs.interpolate(u))); return 2*mu*e+la*np.einsum('iikl->kl',e)*np.eye(3)[:,:,None,None]
    Sv={n:sig(ib,u) for n,u in U.items()}; Ss={n:sig(fb,u) for n,u in U.items()}; vv=dx.sum(1); zc_=G[2].mean(1); q=(zc_>z0+3)&(zc_<z1)
    out=dict(step=a.step,h_airfoil=a.h,h_hole=a.hhole,tets=int(m.t.shape[1]),dof=int(ib.N),mass_g=round(float(vv.sum()*rho*1e6),2),pull_kN=round(float(rho*w*w*(G[2]*dx).sum()/1e3),2),gas_N_per_mm=[Ft,Fa])
    H=json.load(open(a.mouths)) if a.mouths else []; Pb=json.load(open(a.probe)) if a.probe else []
    for case,g in(('spin',0.),('spin_gas',1.)):
        S=Sv['spin']+g*Sv['gas']; T=Ss['spin']+g*Ss['gas']; ve=(vm(S)*dx).sum(1)/vv; VF=vm(T); o=np.argsort(ve[q]); cw=np.cumsum(vv[q][o])/vv[q].sum(); top=VF.max(1); k=int(np.argmax(top)); kq=int(np.argmax(VF[k])); u=U['spin']+g*U['gas']
        r=dict(p50=round(float(ve[q][o][np.searchsorted(cw,.5)])),p99=round(float(ve[q][o][np.searchsorted(cw,.99)])),inside_peak=round(float(ve[q].max())),skin_peak=round(float(top[k])),skin_peak_at=[round(float(GF[i][k,kq]),2) for i in range(3)],max_disp_mm=round(float(np.sqrt((u[ib.nodal_dofs]**2).sum(0)).max()),3))
        for nme,(lo,hi) in dict(root=(rr-hh,rr+1),shank=(rr+1,z0-3),hub_fillet=(z0-3,z0+3)).items():
            s=(zc_>lo)&(zc_<hi); oo=np.argsort(ve[s]); cc=np.cumsum(vv[s][oo])/vv[s].sum(); r[nme]=dict(p99=round(float(ve[s][oo][np.searchsorted(cc,.99)])),max=round(float(ve[s].max())))
        r['holes']=[]; r['probe']=[]
        for h in H:
            e,i=np.array(h['mouth']),np.array(h['in_']); d=(e-i)/np.linalg.norm(e-i); Nn=np.array(h['n']); rv=GF.reshape(3,-1)-e[:,None]; t=d@rv; rad=np.linalg.norm(rv-d[:,None]*t,axis=0); sel=(rad<h['r']*1.07)&(t<h['r']*5)&(t>-np.linalg.norm(e-i)*1.1)
            if not sel.any(): r['holes'].append(dict(name=h['name'],peak=None)); continue
            wv=VF.reshape(-1)[sel]; k0=int(np.argmax(wv)); qv=rv[:,sel][:,k0]; Tk=T.reshape(3,3,-1)[:,:,sel][:,:,k0]; tk=np.array([0,0,1.])-d*d[2]; tk/=np.linalg.norm(tk); b_=np.cross(d,tk); c_=qv-d*(d@qv)
            r['holes'].append(dict(name=h['name'],v=h['v'],peak=round(float(wv[k0])),p995=round(float(np.quantile(wv,.995))),depth=round(float(-(Nn@qv)),2),clock=round(float(np.degrees(np.arctan2(b_@c_,tk@c_)))),max_principal=round(float(np.linalg.eigvalsh(Tk)[-1])),r=h['r']))
        for p in Pb:
            e=np.array(p['mouth']); n=np.array(p['n']); kk=np.array([0,0,1.]); tt=np.cross(kk,n); near=np.argsort(np.linalg.norm(fm-e[:,None],axis=0))[:6]; Tk=T[:,:,near].mean((2,3)); sr,sc,tau=float(kk@Tk@kk),float(tt@Tk@tt),float(kk@Tk@tt); cxy=(sr+sc)/2; rad=math.hypot((sr-sc)/2,tau)
            r['probe'].append(dict(name=p['name'],v=p['v'],radial=round(sr),chordwise=round(sc),shear=round(tau),s1=round(cxy+rad),s2=round(cxy-rad),s1_angle_from_radial=round(math.degrees(.5*math.atan2(2*tau,sr-sc)),1),vm=round(math.sqrt(max(sr*sr+sc*sc-sr*sc+3*tau*tau,0)))))
        out[case]=r
        if a.save: np.savez_compressed(a.save+'_'+case+'.npz',p=m.p,fa=m.facets[:,af],top=VF.mean(1),zz=T[2,2].mean(1))
    out['flat_ends']=[(h[3],h[2]) for h in cyl if h[1]=='Plane' and .02<h[2]<.6 and h[3][2]<z1-3]; out['seconds']=round(time.time()-t0); return out
if __name__=='__main__':
    q=argparse.ArgumentParser(); q.add_argument('step'); q.add_argument('--ep',required=True)
    for n,v in dict(h=1.4,hroot=2.4,hhole=.12,d=.5,rpm=15183.,E=95e3,nu=.28,rho=8700e-12).items(): q.add_argument('--'+n,type=float,default=v)
    q.add_argument('--hslot',type=float); q.add_argument('--hfoot',type=float); q.add_argument('--save'); q.add_argument('--probe'); q.add_argument('--mouths'); a=q.parse_args(); print(json.dumps(main(a)))
