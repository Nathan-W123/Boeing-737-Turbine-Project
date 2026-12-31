"""HP turbine stage model, CFM56-7B27-class. SI units inside. S=sourced, A=assumption."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares
KSI=6.894757; R=287.0
N_RED=15183.0            # S EASA TCDS E.004 max N2 (105%)
N_TO=N_RED/1.05          # 100% speed derived from the TCDS percentage
# ---- materials
RHO_B=8700.              # S CMSX-4 (US9518311)
# S CMSX-4 rupture: patent table 4 (4 clean rows) + Swansea [001] points (760C; mean of 468-705 h at 1050C)
CREEP=np.array([[248,982,275],[103,1121,640],[190,1050,90],[248,1010,82],[750,760,1138],[120,1050,586.5]],float)
def _res(p): 
    s,T,t=CREEP.T; x=np.log10(s); return (p[1]+p[2]*x+p[3]*x*x)*1e3/(T+273.15)-p[0]-np.log10(t)
LMP=least_squares(_res,[20,40,-5,0],x_scale=[10,10,10,1]).x                       # C free
LMP20=np.r_[20.,least_squares(lambda q:_res(np.r_[20.,q]),[40,-5,0]).x]              # C fixed at the customary 20
def _life(p,x,T): return (p[1]+p[2]*x+p[3]*x*x)*1e3/T-p[0]
def rupture_h(s,T):      # lower of the two fits everywhere
    x=np.log10(np.clip(s,60,None)); return 10**np.clip(np.minimum(_life(LMP,x,T),_life(LMP20,x,T)),-6,12)
# S CMSX-4 PLUS Mod B tensile, lower of each pair, used as PROXY for CMSX-4; A 0.90 typical->minimum
_tb=(np.array([70,800,1000,1200,1400,1600,1700])-32)/1.8+273.15
_yb=np.array([137.9,139.4,131.6,135.6,134.7,142.7,98.6])*KSI
def ys_blade(T):         # above 927 C: A linear at the 1600-1700F mean slope, -4.18 MPa/K
    T=np.asarray(T,float); y=np.interp(T,_tb,_yb); return .9*np.where(T>_tb[-1],np.maximum(_yb[-1]-4.18*(T-_tb[-1]),20),y)
# S IN718 forged, Special Metals bulletin (typical); A 0.90 to minimum
RHO_D=8221.; _td=np.array([294.3,922.,977.6])
def ys_disk(T): return .9*KSI*np.interp(T,_td,[155,134,123.])
def uts_disk(T): return .9*KSI*np.interp(T,_td,[187,156,136.5])
# HPT disk alloy switch. PM: Rene 88DT, S 161/214 ksi forging averages (Superalloys 1992); A those are room temperature values,
# falling to 90 % (yield) and 88 % (ultimate) at 649 C and 80 % at 704 C; A density 8330; same 0.90 derate
PM=True
def ysd(T): return .9*KSI*161*np.interp(T,_td,[1,.90,.80]) if PM else ys_disk(T)
def utd(T): return .9*KSI*214*np.interp(T,_td,[1,.88,.78]) if PM else uts_disk(T)
def rhod(): return 8330. if PM else RHO_D
_te=(np.array([70,200,400,600,800,1000,1200,1300])-32)/1.8+273.15
def E_disk(T): return np.interp(T,_te,np.array([29,28.4,27.6,26.7,25.8,24.8,23.7,23.])*KSI*1e9)
def al_disk(T): return np.interp(T,_te,np.array([7.2,7.31,7.53,7.74,7.97,8.09,8.39,8.6])*1.8e-6)
E_B=95e9; G_B=95e9; AL_B=14.5e-6; NU=.28     # A [001] CMSX-4 near 900 C
# ---- variables: name,lo,hi,integer
V=[('rm',.280,.375,0),('phi2',.30,.55,0),('kvx',1.0,1.75,0),('swirl',0,35,0),('Nb',56,90,1),('Nv',28,60,1),
('cx',.022,.040,0),('ctap',.70,1.0,0),('tcr',.14,.26,0),('tct',.09,.20,0),('twr',.0012,.0035,0),('twt',.0008,.0020,0),
('cool',.015,.08,0),('tbc',0,.00020,0),('leany',-.003,.003,0),('leanx',-.003,.003,0),('clr',.0004,.0025,0),
('neck',.35,.65,0),('hroot',.018,.034,0),('rb',.060,.110,0),('wb',.05,.15,0),('hb',.02,.07,0),('tweb',.009,.034,0),('wrim',.028,.062,0),('flt',.5,2.5,0),('wtap',0,1.5,0),('lamh',0,60,0),('zh',.08,.40,0),('zr',.08,.60,0),('skf',-45,20,0),('skr',-45,20,0)]
NM=[v[0] for v in V]; pad=lambda x:list(x)+[0.,0.,.08,.45,-15.,-25.][6-(len(V)-len(x)):] if len(x)<len(V) else list(x); LO=np.array([v[1] for v in V]); HI=np.array([v[2] for v in V]); INT=np.array([v[3] for v in V],bool)
# ---- cycle (A unless noted)
W=59.; PR_B,PR_H=2.7,10.67; ETP_B,ETP_H=.89,.886; WF=1.335; LHV=43.1e6; CPA,CPG,G=1055.,1235.,1.303; CPM=1175.  # CPM: mean product cp, 298 K to T4
F_NGV,F_PURGE=.08,.015
T25=288.15*PR_B**(.2857/ETP_B); T3=T25*PR_H**(.277/ETP_H); P3=101325*PR_B*PR_H
P_HPC=W*CPA*(T3-T25); P4=.955*P3
S=np.linspace(0,1,9)
def cycle(cool,dT4=0.,dT3=0.):
    wb=W*(1-cool-F_NGV-F_PURGE); f=WF/wb
    t3=T3+dT3; T4=(wb*CPA*(t3-298)+WF*LHV*.995)/((wb+WF)*CPM)+298+dT4
    w41=wb+WF+W*F_NGV; T41=((wb+WF)*CPG*T4+W*F_NGV*CPA*t3)/((wb+WF)*CPG+W*F_NGV*CPA)
    return w41,T4,T41
def airfoil(bi,bo,cx,tc,tw,n=26):
    """vectorised over stations: camber = quadratic Bezier matching the flow angles; returns outer,inner polygons (m)"""
    u=(1-np.cos(np.linspace(0,np.pi,n)))/2; bi,bo,cx,tc,tw=[np.asarray(a)[:,None] for a in(bi,bo,cx,tc,tw)]
    xm=.45*cx; y1=xm*np.tan(bi); y2=y1-(cx-xm)*np.tan(bo)
    x=2*u*(1-u)*xm+u*u*cx; y=2*u*(1-u)*y1+u*u*y2
    dx=2*(1-2*u)*xm+2*u*cx; dy=2*(1-2*u)*y1+2*u*y2; L=np.hypot(dx,dy); nx,ny=-dy/L,dx/L
    c=np.hypot(cx,y2)
    ht=5*tc*c*(.2969*np.sqrt(u)-.126*u-.3516*u**2+.2843*u**3-.1015*u**4)+.0005*u  # 1 mm trailing edge
    hi=np.maximum(ht-tw,0)
    o=np.stack([np.concatenate([x+nx*ht,(x-nx*ht)[:,::-1]],1),np.concatenate([y+ny*ht,(y-ny*ht)[:,::-1]],1)],2)
    i=np.stack([np.concatenate([x+nx*hi,(x-nx*hi)[:,::-1]],1),np.concatenate([y+ny*hi,(y-ny*hi)[:,::-1]],1)],2)
    return o,i,c[:,0]
def poly(p):
    x,y=p[...,0],p[...,1]; X,Y=np.roll(x,-1,1),np.roll(y,-1,1); k=x*Y-X*y
    A=k.sum(1)/2; sx=((x+X)*k).sum(1)/6; sy=((y+Y)*k).sum(1)/6
    Iyy=((x*x+x*X+X*X)*k).sum(1)/12; Ixx=((y*y+y*Y+Y*Y)*k).sum(1)/12; Ixy=((x*Y+2*x*y+2*X*Y+X*y)*k).sum(1)/24
    sg=np.sign(A); return [q*sg for q in(A,sx,sy,Ixx,Iyy,Ixy)]
def section(o,i):
    a,b=poly(o),poly(i); A,sx,sy,Ix,Iy,Ixy=[p-q for p,q in zip(a,b)]
    cx,cy=sx/A,sy/A; return A,cx,cy,Ix-A*cy**2,Iy-A*cx**2,Ixy-A*cx*cy
def cumint_tip(f,z):     # integral from z to tip
    s=(f[1:]+f[:-1])/2*np.diff(z); return np.concatenate([np.cumsum(s[::-1])[::-1],[0]])
def beam_freq(EI,m,L,Fc,nm=2):
    """clamped-free bending, nodal arrays; geometric stiffness from tension Fc"""
    n=len(EI)-1; l=L/n; K=np.zeros((2*n+2,)*2); M=K.copy()
    k=np.array([[12,6*l,-12,6*l],[6*l,4*l*l,-6*l,2*l*l],[-12,-6*l,12,-6*l],[6*l,2*l*l,-6*l,4*l*l]])/l**3
    g=np.array([[36,3*l,-36,3*l],[3*l,4*l*l,-3*l,-l*l],[-36,-3*l,36,-3*l],[3*l,-l*l,-3*l,4*l*l]])/(30*l)
    mm=np.array([[156,22*l,54,-13*l],[22*l,4*l*l,13*l,-3*l*l],[54,13*l,156,-22*l],[-13*l,-3*l*l,-22*l,4*l*l]])*l/420
    for e in range(n):
        q=slice(2*e,2*e+4); K[q,q]+=k*(EI[e]+EI[e+1])/2+g*(Fc[e]+Fc[e+1])/2; M[q,q]+=mm*(m[e]+m[e+1])/2
    w=eigh(K[2:,2:],M[2:,2:],eigvals_only=True,subset_by_index=[0,nm-1]); return np.sqrt(np.maximum(w,0))/2/np.pi
def tors_freq(GJ,Jp,L):
    n=len(GJ)-1; l=L/n; K=np.zeros((n+1,n+1)); M=K.copy()
    for e in range(n):
        q=slice(e,e+2); K[q,q]+=(GJ[e]+GJ[e+1])/2/l*np.array([[1,-1],[-1,1]]); M[q,q]+=(Jp[e]+Jp[e+1])/2*l/6*np.array([[2,1],[1,2]])
    return np.sqrt(eigh(K[1:,1:],M[1:,1:],eigvals_only=True,subset_by_index=[0,0])[0])/2/np.pi
def disk_profile(d,r):
    """full thickness; web tapers from tw*(1+wtap) at the bore to tw at the rim; smooth blends: length = flt (bore) or 2.5 (rim) x half the thickness step"""
    rb,wb,hb,tw,wr,rr,flt=d[:7]; tp=d[7] if len(d)>7 else 0.; ti=min(tw*(1+tp),wb); lt=flt*abs(wb-ti)/2; lr=2.5*abs(wr-tw)/2; a=rb+hb; e=rr-.010; b,c=a+lt,e-lr
    if b>c: k=max(e-a,1e-4)/max(lt+lr,1e-9); b,c=a+lt*k,e-lr*k
    ss=lambda x:(lambda t:t*t*(3-2*t))(np.clip(x,0,1)); web=ti+(tw-ti)*np.clip((r-a)/(e-a),0,1)
    return wb+(web-wb)*ss((r-a)/max(b-a,1e-6))+(wr-web)*ss((r-c)/max(e-c,1e-6))
def blends(d):
    rb,wb,hb,tw,wr,rr,flt=d[:7]; tp=d[7] if len(d)>7 else 0.; ti=min(tw*(1+tp),wb); lt=flt*abs(wb-ti)/2; lr=2.5*abs(wr-tw)/2; a=rb+hb; e=rr-.010; b,c=a+lt,e-lr
    if b>c: k=max(e-a,1e-4)/max(lt+lr,1e-9); b,c=a+lt*k,e-lr*k
    return a,b,c,e
def rgrid(d,n):
    """radial mesh lines packed at the bore and at the web ends of both blends, where the stress peaks"""
    a,b,c,e=blends(d); x=np.linspace(d[0],d[5],1601); w=1+5*np.exp(-((x-b)/(.25*max(b-a,.004)))**2)+5*np.exp(-((x-c)/(.25*max(e-c,.003)))**2)+6*np.exp(-(x-d[0])/.004)
    q=np.r_[0,np.cumsum((w[1:]+w[:-1])/2)]; return np.interp(np.linspace(0,1,n+1),q/q[-1],x)
def disk_solve(h,r,om,p_rim,T,Tref=294.,E=None,al=None,nu=NU,rho=RHO_D):
    """1-D axisymmetric plane-stress FE in u(r); h,T at element mid points; p_rim outward traction (Pa)"""
    n=len(r)-1; rm=(r[1:]+r[:-1])/2; l=np.diff(r)
    E=E_disk(T) if E is None else np.full(n,E); al=al_disk(T) if al is None else np.full(n,al); eth=al*(T-Tref)
    q=E/(1-nu*nu); Br=np.stack([-1/l,1/l]); Bt=np.stack([.5/rm,.5/rm]); w=h*rm*l
    d0=np.zeros(n+1); d1=np.zeros(n); f=np.zeros(n+1)
    ke=lambda a,b: q*w*(Br[a]*Br[b]+Bt[a]*Bt[b]+nu*(Br[a]*Bt[b]+Bt[a]*Br[b]))
    np.add.at(d0,np.arange(n),ke(0,0)); np.add.at(d0,np.arange(1,n+1),ke(1,1)); d1+=ke(0,1)
    fb=rho*om*om*rm*w/2
    for a in(0,1): np.add.at(f,np.arange(a,n+a),fb+E/(1-nu)*eth*w*(Br[a]+Bt[a]))
    f[-1]+=p_rim*h[-1]*r[-1]
    from scipy.linalg import solveh_banded
    u=solveh_banded(np.stack([np.r_[0,d1],d0]),f); er=np.diff(u)/l-eth; et=(u[1:]+u[:-1])/2/rm-eth
    return rm,q*(er+nu*et),q*(et+nu*er),u
MISS=[('hot-day take-off',2.5/60,1.00,45.,25.),('climb',18/60,.98,-110.,-40.),('cruise',75/60,.945,-260.,-110.)]  # A name,h,N/N100,dT4,dT3
GREF=588034.   # candidate 1: gas force x height^2 / (chord^2 x thickness ratio)
NOTCH=.5   # local peak at the cavity ends, added after the 3-D blade check (beam alone reads low)
TIP3D=2.1  # extra outer-span stress of the twisted, tapered hollow section seen in 3-D (beam theory misses it)
NFL=20000                # A design life, flights
# film holes: surface stress influence of a leaned hole in a 1.5 mm wall for radial, chordwise and shear stress (holeinf.py, 3-D quadratic tets; matched the drawn blade within 8 %)
import os as _os
_HL=np.load(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'holecompact.npz')); HLAM=np.array(sorted(float(k[2:]) for k in _HL.files if k[0]=='I')); HI_=[_HL[f'I_{l:g}'].astype(float) for l in HLAM]; HW=[_HL[f'w_{l:g}'].astype(float) for l in HLAM]
def hole_peak(lam,skew,sr,sc,ta,sth):
    """arrays of wall states (radial, chordwise, shear, thermal) -> peak von Mises at the hole. skew = lean direction turned from the radius toward the trailing edge, degrees"""
    a=np.radians(skew); c,s=np.cos(a),np.sin(a); z=sr*c*c+sc*s*s+2*ta*s*c; x=sr*s*s+sc*c*c-2*ta*s*c; t=(sc-sr)*s*c+ta*(c*c-s*s); k=int(np.clip(np.searchsorted(HLAM,lam)-1,0,len(HLAM)-2)); f=(lam-HLAM[k])/(HLAM[k+1]-HLAM[k]); o=[]
    for q in(k,k+1):
        I,w=HI_[q],HW[q][:,None]; A=[I[0,m][:,None]*(z+sth*w)+I[1,m][:,None]*(x+sth*w)+I[2,m][:,None]*t for m in range(6)]
        o.append(np.sqrt(.5*((A[0]-A[1])**2+(A[1]-A[2])**2+(A[2]-A[0])**2)+3*(A[3]**2+A[4]**2+A[5]**2)).max(0))
    return o[0]*(1-f)+o[1]*f
K_M=25.   # A wall conductivity W/mK
def nf_median(de):       # A assumed strain-life line for [001] CMSX-4 near 800-850 C: 1.1 % range at 1e4 cycles for R=-1, slope -0.09; root 2 on strain for a 0-to-max cycle
    return 1e4*(1.1/(np.sqrt(2)*np.maximum(de*100,1e-3)))**(1/.09)
CRIT={'blade yield':1.25,'creep life':3.,'metal temp':1100.,'disk yield':1.10,'burst 120%':1.0,'blade neck':1.3,'disk post':1.3,'lobe shear':1.3,
'vibration':.10,'tip gap':.25,'flare':20.,'mach':1.25,'hub reaction':.10,'zweifel':(.6,1.05),'exit mach':.60,'rim fit':1.0}
def evaluate(x,full=False,nd=60):
    d=dict(zip(NM,x)); Nb,Nv=round(d['Nb']),round(d['Nv']); om=2*np.pi*N_TO/60; omr=2*np.pi*N_RED/60; rm=d['rm']; U=om*rm
    w41,T4,T41=cycle(d['cool']); wr=w41+0.5*W*d['cool']              # A half the rotor coolant does work
    dh=P_HPC/.99/wr; Vx2=d['phi2']*U; Vx3=Vx2*d['kvx']; Vt3=Vx3*np.tan(np.radians(d['swirl'])); Vt2=dh/U-Vt3
    P02=P4*.98; T3s0=T41-dh/CPG; ex=G/(G-1); g=G*R
    V2=np.hypot(Vx2,Vt2); T2=T41-V2**2/2/CPG; M2=V2/np.sqrt(g*T2) if T2>300 else 9; V3=np.hypot(Vx3,Vt3); T3st=T3s0-V3**2/2/CPG
    W2=np.hypot(Vx2,Vt2-U); W3=np.hypot(Vx3,Vt3+U)
    if T2<500 or T3st<400: return (1e6,{}) if not full else (1e6,{},{})
    P2=P02*(T2/T41)**ex; A2=w41*R*T2/P2/Vx2; h2=A2/2/np.pi/rm
    b2=np.arctan2(Vt2-U,Vx2); b3=np.arctan2(Vt3+U,Vx3); a2=np.arctan2(Vt2,Vx2); mu=5.5e-5
    pitch=2*np.pi*rm/Nb; cx=d['cx']; eta=.88; h3=h2*1.3; clrrun=d['clr']*.6
    te=.001+2*d['tbc']
    def losses(h,clr):
        def sod(turn,Dh,V,rho,k0,ar): 
            xi=.04+.06*(turn/100)**2; Re=max(rho*V*Dh/mu,1e4); return (1e5/Re)**.25*((1+xi)*(k0+.075*ar)-1)
        r2=P2/R/T2; r3=P3s/R/T3st
        cxn=.034; on=2*np.pi*rm/Nv*np.cos(a2); Dn=2*h2*on/(h2+on); xn=sod(np.degrees(a2),Dn,V2,r2,.993,cxn/h2)
        o=pitch*np.cos(b3); Dr=2*h*o/(h+o); xr=sod(np.degrees(b2+b3),Dr,W3,r3,.975,cx/h)
        zw=2*np.cos(b3)**2*(np.tan(b2)*Vx2/Vx3+np.tan(b3))*pitch/(.9*cx)
        xr+=.25*te/o*.2+.10*max(d['tcr']-.18,0)+.12*(zw-.85)**2+.25*max(M3r-.95,0)**2; xn+=.25*max(M2-.95,0)**2
        e=1/(1+(xr*W3**2/2+xn*V2**2/2*T3st/T2)/dh)
        zn=2*np.cos(a2)**2*np.tan(a2)*(2*np.pi*rm/Nv)/(.9*.034); e-=.12*(zn-.85)**2+.15*Vt3**2/2/dh+2.0*e*clr/h+.25*d['cool']        # A 2.0 pt per 1% gap/height; coolant mixing
        return e,zw
    M3r=W3/np.sqrt(g*T3st); zw=0
    P3s=P02*.25
    def pressures(eta):
        P03=P02*max(1-dh/eta/CPG/T41,.02)**ex; return P03,P03*(T3st/T3s0)**ex
    for _ in range(6):
        P03,P3s=pressures(eta); h3=w41*R*T3st/P3s/Vx3/2/np.pi/rm; h=(h2+h3)/2; eta,zw=losses(h,clrrun); eta=np.clip(eta,.4,.97)
    if not .015<h<.12: return (1e6,{}) if not full else (1e6,{},{})
    rh=rm-h/2; rt=rm+h/2; z=S*h; r=rh+z
    # free-vortex angles
    Vt2r=Vt2*rm/r; Vt3r=Vt3*rm/r; Ur=om*r; bi=np.arctan2(Vt2r-Ur,Vx2); bo=np.arctan2(Vt3r+Ur,Vx3)
    ct=1+(d['ctap']-1)*S; cxs=cx*ct; tc=d['tcr']+(d['tct']-d['tcr'])*S; tw=d['twr']+(d['twt']-d['twr'])*S
    o,i,c=airfoil(bi,bo,cxs,tc,tw); A,gx,gy,Ix,Iy,Ixy=section(o,i); per=np.hypot(*np.moveaxis(np.diff(o,axis=1),2,0)).sum(1)
    mA=RHO_B*A*1.06+5500*d['tbc']*per                                  # A 6% for internal ribs; TBC carried as dead mass
    y=d['leany']*S; xx=d['leanx']*S
    Ft=wr*(Vt2+Vt3)/Nb/h; Fa=pitch*(P2-P3s)-w41*(Vx3-Vx2)/Nb/h
    def stress(w,gas):
        F=cumint_tip(mA*w*w*r,z); Mt=np.zeros(9); Ma=np.zeros(9)
        J=lambda q:cumint_tip(q,z)
        Mt=w*w*(y*J(mA*r)-r*J(mA*y)); Ma=w*w*(xx*J(mA*r)-J(mA*r*xx))    # positive = pulling the tip toward +y / +x; sign corrected after the 3-D check
        if gas: q=(h-z)**2/2; Mt=Mt+gas*Ft*q; Ma=Ma+gas*Fa*q
        # +y is the direction of rotation; bending: sigma = -(kx X + ky Y)
        D=Ix*Iy-Ixy**2; kx=(Ma*Ix-Mt*Ixy)/D; ky=(Mt*Iy-Ma*Ixy)/D
        sg=(F/A)[:,None]-kx[:,None]*(o[...,0]-gx[:,None])-ky[:,None]*(o[...,1]-gy[:,None]); return F,F/A,sg
    # --- temperatures
    rho_m=(P2/T2+P3s/T3st)/2/R; Wm=(W2+W3*2)/3; k_g=.10; Re=rho_m*Wm*c.mean()/mu; hg=1.3*.037*Re**.8*.89*k_g/c.mean()
    mc=d['cool']*W/Nb; Wst=mc*1100*.65/(hg*per.mean()*h)*(1+hg*d['tbc']/1.0); ef=.22*min(d['cool']/.03,1)*(.88-.5*(d['zh']+d['zr']))/.80  # A internal eff .65, film .22 (two rows, none on the nose), TBC k=1.0
    th=(Wst+ef*(1-.65))/(Wst+1-ef*.65)
    prof=50-250*(S-.6)**2/.36                                        # A radial gas profile, +50 K at 60% span
    def Tm(dT4,dT3,nr=1.):
        w4,_,t41=cycle(d['cool'],dT4,dT3); Tr=t41-U*nr*(2*Vt2*nr-U*nr)/2/CPG+prof; Tc=T3+dT3+10; return Tr-th*(Tr-Tc)
    Thot=Tm(45,25); F,sa,sg=stress(omr,1.); _,_,s0=stress(omr,0.)
    pk=np.maximum(sg.max(1),s0.max(1))+NOTCH*sa+TIP3D*sa[0]*np.maximum(S-.5,0)+1e4; sfb=(ys_blade(Thot)/(pk/1e6)); 
    D=np.zeros(9)
    for _,hrs,nr,a,b in MISS:
        _,sm,s=stress(om*nr,1. if nr==1 else .85 if nr>.97 else .45); D+=NFL*hrs/rupture_h((s.max(1)+NOTCH*sm+TIP3D*sm[0]*np.maximum(S-.5,0))/1e6,Tm(a,b,nr))
    life=1/D.max()                                                    # multiples of the 20 000-flight life
    # --- film holes: suction-side row at chord share u=0.20 and pressure-side row at u=0.70, zh to 88 % span, leaned lamh degrees from the skin normal toward the span. None on the nose: the real blade has too little metal there
    Trz=(Thot-th*(T3+35.))/(1-th); sth=E_B*AL_B*(hg/(1+hg*d['tbc']/1.0)*(Trz-Thot)*tw/K_M)/2/(1-.3); zq=np.linspace(d['zh'],.88,9); nn=o.shape[1]//2; uu_=(1-np.cos(np.linspace(0,np.pi,nn)))/2
    def atu(q,u,ps):
        k=int(np.searchsorted(uu_,u)); f=(u-uu_[k-1])/(uu_[k]-uu_[k-1]); w=q[:,nn:][:,::-1] if ps else q[:,:nn]; return w[:,k-1]*(1-f)+w[:,k]*f
    nose=lambda q,m0:q[:,0]+.40*m0*np.clip((S-.4)/.2,0,1); front=lambda q,m0:atu(q,.20,0)*np.interp(S,[0,.30,.88],[1.,.96,.70])+.12*m0*np.clip((.30-S)/.20,0,1); rear=lambda q,m0:atu(q,.70,1)+10e6      # beam values plus the 3-D differences found in cmp2.py and cmp3d.py
    # in-plane shear and chordwise stress: shapes taken from a hole-free 3-D run of candidate 1, scaled with edge slope (taper) and with gas bending
    geo=((1-d['ctap'])*cx/h)/.1463; gb=np.hypot(Ft,Fa)*h*h/(c.mean()**2*tc.mean())/GREF; zf,zb=np.linspace(d['zh'],.88,5),np.linspace(d['zr'],.88,5); at_=lambda zz,v:np.interp(zz,S,v); ramp=lambda zz,q0,q1:q0+(q1-q0)*(zz-.32)/.56
    def rows(ss,s0_,m0,gas):
        o=[]
        for zz,q_,ks,kc,g0,g1,gc,sk in((zf,front,(-.20,-.22),-.10,-16.,-6.,-10.,d['skf']),(zb,rear,(-.30,-.15),0.,-51.,-13.,28.,d['skr'])):
            a=at_(zz,q_(s0_,m0))/1e6; b=np.maximum(at_(zz,q_(ss,m0))/1e6,0); ts=ramp(zz,*ks)*a*geo; o.append((sk,zz,a,kc*a,ts)); o.append((sk,zz,b,kc*a+gc*gb,ts+ramp(zz,g0,g1)*gb))
        return o
    HP=[hole_peak(d['lamh'],sk,a,b_,t_,at_(zz,sth)/1e6)*1.15 for sk,zz,a,b_,t_ in rows(sg,s0,sa[0],1)]      # 15 % allowance: covers the misses against the drawn blade when the worse of the two load cases is compared
    pkh=np.array(HP)*1e6; zqs=np.array([zf,zf,zb,zb]); sfh=(ys_blade(np.array([at_(q,Thot) for q in zqs]))/(pkh/1e6)).min(); _,sm1,s1_=stress(om,1.); _,_,s10=stress(om,0.)
    peh=np.array([hole_peak(d['lamh'],sk,a,b_,t_,at_(zz,sth)/1e6)*1.15 for sk,zz,a,b_,t_ in rows(s1_,s10,sm1[0],1)]); nfh=float(nf_median(peh.max()*1e6/E_B)); zq=zf; sh_=np.stack([at_(zf,front(sg,sa[0])),at_(zb,rear(sg,sa[0]))]); Kh=0.
    # --- nose, cooled from inside only: stagnation-line heating on a cylinder of the nose diameter, A turbulence factor 1.5, A nose passage cools 1.5 times harder than the blade average
    Dn_=2*1.1019*tc**2*c+2*d['tbc']; hn=1.5*1.14*np.sqrt(P2/R/T2*W2*Dn_/mu)*.867*k_g/Dn_; hne=hn/(1+hn*d['tbc']/1.0); hcn=1.5*mc*1100*.65/(per.mean()*h); thn=hcn/(hcn+hne)
    def Tnose(dT4,dT3,nr=1.):
        w4,_,t41=cycle(d['cool'],dT4,dT3); Tr=t41-U*nr*(2*Vt2*nr-U*nr)/2/CPG+prof; return Tr-thn*(Tr-(T3+dT3+10))
    Dn=np.zeros(9)
    for _,hrs,nr,a,b in MISS:
        _,sm,s=stress(om*nr,1. if nr==1 else .85 if nr>.97 else .45); Dn+=NFL*hrs/rupture_h(np.maximum(nose(s,sm[0]),1e6)/1e6,Tnose(a,b,nr))
    lifen=1/Dn.max(); Tnh=Tnose(45,25)
    Tpk=max((Thot+.10*(T41-T3)).max(),Tnh.max())-273.15                              # A local hot spot
    # --- attachment (3 lobes)
    hsh=.010; rn=rh-.004-hsh; rr=rn-d['hroot']; L=d['wrim']; pn=2*np.pi*rn/Nb; wn=d['neck']*pn
    m_pl=RHO_B*2*np.pi*rh/Nb*L*.004; m_sh=RHO_B*wn*L*hsh; Ar=.62*wn*d['hroot']; m_rt=RHO_B*Ar*L
    Faf=F[0]; w2=omr**2; Fn=Faf+w2*(m_pl*rh+m_sh*(rn+hsh/2)); Fr=Fn+w2*m_rt*(rr+d['hroot']/2)
    sn=Fn/(wn*L)/1e6; sf_n=ys_blade(1023.)/sn                          # A neck at 750 C
    pb=2*np.pi*rr/Nb; wpost=pb-.36*wn*1.0; A_ring=np.pi*(rn**2-rr**2)/Nb-Ar; Fp=Fr+w2*rhod()*A_ring*L*(rn+rr)/2
    Trim=893.; sp=Fp/(wpost*L)/1e6; sf_p=ysd(Trim)/sp               # A rim 620 C
    # disk post narrowest at the top lobe
    wtop=pn-wn*1.12; stop=(Fr*.45)/(max(wtop,1e-4)*L)/1e6; sf_p=min(sf_p,ysd(Trim)/stop)
    tl=d['hroot']/3*.52; ss=Fr/(6*tl*L)/1e6; sf_s=.577*min(ysd(Trim),ys_blade(1000.))/ss
    # --- disk
    dp=(d['rb'],d['wb'],d['hb'],d['tweb'],d['wrim'],rr,d['flt'],d['wtap']); rg=np.linspace(d['rb'],rr,nd+1); mid=(rg[1:]+rg[:-1])/2; hd=disk_profile(dp,mid)
    Td=723.+(Trim-723.)*((mid-d['rb'])/(rr-d['rb']))**2                 # A bore 450 C, rim 620 C
    prim=Fp*Nb/(2*np.pi*rr*L); _,sr,st,u=disk_solve(hd,rg,omr,prim,Td,rho=rhod()); vm=np.sqrt(sr**2-sr*st+st**2)/1e6; sfd=(ysd(Td)/vm).min()
    sfd1=sfd
    k=(1.2)**2; dr=np.diff(rg); wA=hd*dr
    savg=k*(omr**2*rhod()*(mid**2*wA).sum()+prim*rr*L)/wA.sum()/1e6; burst=.85*(utd(Td)*wA).sum()/wA.sum()/savg   # A 0.85 burst factor
    m_disk=rhod()*(2*np.pi*mid*wA).sum()+Nb*rhod()*A_ring*L; m_bl=(cumint_tip(mA,z)[0]+m_pl+m_sh+m_rt)*Nb
    # --- growth and gap
    ub=np.interp(1,[0,1],[0,cumint_tip(sa/E_B,z)[0]])+AL_B*(Thot.mean()-294)*h+AL_B*(950-294)*(rh-rr)+u[-1]
    us=al_disk(870.)*(870-294)*rt+.0002                                # A shroud ring at 597 C with clearance control
    gap=(d['clr']-(ub-us)-.00015)*1e3                                 # A 0.15 mm manoeuvre / ovality closure
    gap_to=d['clr']-(ub*1.0-us)
    # efficiency with the solved running gap
    eta,zw=losses(h,max(gap_to,.0)); 
    # --- vibration
    tr=(Ix+Iy)/2; dl=np.hypot((Ix-Iy)/2,Ixy); I1,I2=tr-dl,tr+dl; Fc=stress(om,0)[0]; mass=mA
    f1=beam_freq(E_B*I1,mass,h,Fc); f2=beam_freq(E_B*I2,mass,h,Fc,1)
    Am=(np.abs(poly(o)[0])+np.abs(poly(i)[0]))/2; J=4*Am**2*tw/(per); ft=tors_freq(G_B*J,RHO_B*(Ix+Iy)*1.06,h)
    fr=np.array([f1[0],f2[0],ft,f1[1]])*.92                             # A root flexibility
    n0,n1=13500/60,N_RED/60; orders=list(range(1,9))+[Nv]; vm_=9.; who=''
    for q,nmn in zip(fr,('1F','1E','1T','2F')):
        for e in orders:
            a,b=e*n0,e*n1; m=0 if a<=q<=b else (a-q)/a if q<a else (q-b)/b
            if a<=q<=b: m=-min(q-a,b-q)/q
            if m<vm_: vm_,who=m,f'{nmn} vs {e}E'
    # --- geometry
    flare=np.degrees(np.arctan(max(h3-h2,0)/2/cx)); Vt2h=Vt2*rm/rh;Vt3h=Vt3*rm/rh; reac=1-(Vt2h-Vt3h)/(2*om*rh); M3=V3/np.sqrt(g*T3st)
    g_={}; c_=CRIT
    g_['blade yield']=sfb.min()/1.25-1; g_['creep life']=np.log10(max(life/3,1e-9)); g_['nose creep']=np.log10(max(lifen/3,1e-9)); g_['metal temp']=(1100-Tpk)/100
    g_['disk yield']=sfd/1.10-1; g_['burst 120%']=burst-1; g_['blade neck']=sf_n/1.3-1; g_['disk post']=sf_p/1.3-1; g_['lobe shear']=sf_s/1.3-1
    g_['vibration']=(vm_-.10); g_['tip gap']=(gap-.25)/.25; g_['flare']=(20-flare)/20; g_['mach']=1-max(M2/1.15,M3r/1.25)
    g_['hub reaction']=reac-.10; g_['zweifel']=min(zw-.6,1.05-zw); g_['exit mach']=1-M3/.60
    g_['rim fit']=min(L/(cx*1.12)-1,(rr-d['rb']-d['hb']-.5*(d['flt']*abs(d['wb']-d['tweb']*(1+d['wtap']))+2.5*abs(L-d['tweb']))-.010)/.05, d['wb']/d['tweb']-1)
    g_['hole peak']=sfh/1.25-1; g_['hole fatigue']=np.log10(nfh/(3*NFL))
    g_['root room']=wn/.008-1                                          # neck at least 8 mm wide so cooling passages fit
    others=sum(max(-v,0) for v in g_.values())
    if full or others<.5:                                              # 2-D axisymmetric FE, graded mesh, stresses carried to the surface; 1.5 % allowance for the coarser search mesh
        from fefast import axisym; from fe2d import surface_sf
        nr,nz=(240,32) if full else (70,8); r2=rgrid(dp,nr); hw=disk_profile(dp,r2)/2; Tn=723.+(Trim-723.)*((r2-d['rb'])/(rr-d['rb']))**2
        FE=axisym(r2,hw,omr,prim,Tn,nz=nz,rho=rhod(),grade=1.6); sfd=surface_sf(FE,nr,nz,ysd); g_['disk yield']=sfd/(1.10 if full else 1.1165)-1; screened=0.
    else: g_['disk yield']=.85*sfd/1.1165-1; screened=1000.               # not fully checked: always ranked behind every fully checked design
    fuel=.7*(1-eta)*100+.4*d['cool']*100+.0055*(m_disk+m_bl)            # A exchange rates -> percent fuel burn index
    pen=sum(max(-v,0)**1 for v in g_.values()); J=fuel+30*pen+(5 if pen>0 else 0)*min(pen*10,1)+screened
    if not full: return J,g_
    return J,g_,dict(eta=eta,fuel=fuel,T4=T4,T41=T41,T3=T3,P_MW=P_HPC/1e6,PR=P02/P03,U=U,psi=dh/U**2,phi=Vx3/U,Vx2=Vx2,Vx3=Vx3,Vt2=Vt2,Vt3=Vt3,M2=M2,M3r=M3r,M3=M3,
      reaction_hub=reac,reaction_mid=1-(Vt2-Vt3)/(2*U),h=h,h2=h2,h3=h3,rh=rh,rt=rt,rn=rn,rr=rr,zw=zw,flare=flare,a2=np.degrees(a2),
      Thot=Thot,Tpk=Tpk,theta=th,hg=hg,sfb=sfb,pk=pk/1e6,sg=sg,s0=s0,sa=sa/1e6,life=life,Dmg=D,sfd=sfd,sfh=sfh,lifen=lifen,Tnh=Tnh,hn=hn,thn=thn,nfh=nfh,pkh=pkh/1e6,sth=sth/1e6,Kh=Kh,zq=zq,zqs=zqs,gb=gb,geo=geo,peh=peh,sh=sh_/1e6,sfd1=sfd1,FE=FE,burst=burst,sf_n=sf_n,sf_p=sf_p,sf_s=sf_s,gap=gap,gap_to=gap_to*1e3,
      growth=ub*1e3,shroud=us*1e3,fr=fr,vib=vm_,who=who,m_disk=m_disk,m_bl=m_bl,m_blade=m_bl/Nb,o=o,i=i,gx=gx,gy=gy,y=y,xx=xx,bi=np.degrees(bi),bo=np.degrees(bo),
      c=c,cxs=cxs,tc=tc,tw=tw,z=z,rg=rg,mid=mid,hd=hd,sr=sr/1e6,st=st/1e6,vm=vm,Td=Td,prim=prim/1e6,u=u*1e3,F=F,A=A,AN2=np.pi*(rt**2-rh**2)*N_RED**2,wn=wn,pn=pn,dp=dp,Ft=Ft,Fa=Fa,savg=savg,m_cool=mc)
def vec(**k): return np.array([k[n] for n in NM],float)
