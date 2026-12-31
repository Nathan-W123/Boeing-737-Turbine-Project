"""Whole-engine cycle, mean-line and strength model. Module split fixed at the HP module's cycle (OPR 28.8). S=sourced A=assumption"""
from model import *
import json
N1_RED=5382.; N1=N1_RED/1.04                      # S TCDS max N1 (104%)
F_REQ=121430.                                      # S TCDS 12143 daN
FW=3                                               # A the fan disk is three thin webs side by side, each with a third of the blade pull
RT=.7747; NFAN=24                                  # public 61 in fan, 24 blades (A: from memory)
WTOT=366.; BPR=WTOT/W-1                            # A
EV=[('fpr',1.55,1.80),('fan_ht',.28,.38),('fan_c',.22,.34),('rb',.36,.50),('phib',.45,.75),('ARb',1.5,3.2),('sigb',1.0,2.0),('Rb',.45,.75),
('hc_ht',.55,.75),('vci',130,200),('rce',.21,.29),('vce',110,160),('Rc',.45,.80),('sl',-.35,.35),('sigc',1.0,2.2),('ARci',1.2,2.6),('ARce',.9,1.8),
('rli',.32,.48),('rle',.46,.60),('vl',160,260),('Rl',.35,.60),('ARli',1.8,4.0),('ARle',3.0,7.0),('zwl',.75,1.05),
('dlp',.080,.112),('klp',.45,.80),('dhp',.13,.24),('thp',.004,.012),('hburn',.060,.120),('lburn',.16,.32),('lgap',.045,.110),('klpb',.25,1.5),('khpb',.15,1.5)]
EN=[v[0] for v in EV]; ELO=np.array([v[1] for v in EV]); EHI=np.array([v[2] for v in EV])
EB=dict(fpr=1.65,fan_ht=.31,fan_c=.27,rb=.45,phib=.60,ARb=2.2,sigb=1.35,Rb=.55,hc_ht=.65,vci=165,rce=.245,vce=140,Rc=.55,sl=0.,sigc=1.35,ARci=1.9,ARce=1.3,
rli=.43,rle=.52,vl=200,Rl=.48,ARli=2.6,ARle=4.8,zwl=.9,dlp=.105,klp=.60,dhp=.17,thp=.007,hburn=.09,lburn=.22,lgap=.045,klpb=1.,khpb=1.)
TI=lambda T:np.interp(T,[290,420,590,700],[830,690,560,480])          # A Ti-6Al-4V minimum yield MPa
CR_L=lambda T:np.interp(T,[1000,1089,1144,1200,1260],[430,290,190,115,60])  # A cast Ni blade, 10 000 h rupture MPa
MATN=[4430.,8221.]
def comp_stage(P0,T0,w,dh,U,rm,Vx,R_,sig,ar,om,clr,name):
    ps=dh/U**2; ph=Vx/U; tb1,tb2=(R_+ps/2)/ph,(R_-ps/2)/ph; ta1,ta2=(1-R_-ps/2)/ph,(1-R_+ps/2)/ph
    c=lambda t:1/np.hypot(1,t); T1=T0-(Vx/c(ta1))**2/2/CPA; g=1.39; ex=g/(g-1); P1=P0*(T1/T0)**ex; A=w*287*T1/P1/Vx; h=A/2/np.pi/rm
    DF=1-c(tb1)/c(tb2)+c(tb1)/2/sig*(tb1-tb2); DFs=1-c(ta2)/c(ta1)+c(ta2)/2/sig*(ta2-ta1); dH=c(tb1)/c(tb2)
    rt=rm+h/2; M1t=np.hypot(Vx,om*rt-ta1*Vx)/np.sqrt(g*287*T1); M1m=Vx/c(tb1)/np.sqrt(g*287*T1); M2a=Vx/c(ta2)/np.sqrt(g*287*(T1+R_*dh/CPA))
    lo=lambda D,cb:2*sig/cb*(.0055+.045*max(D,0)**3+.16*max(D-.5,0)**2)            # A Lieblein-type profile loss
    e=1-((lo(DF,c(tb2))+.012+.08*max(M1m-.8,0)**2)*(Vx/c(tb1))**2+(lo(DFs,c(ta1))+.012+.08*max(M2a-.8,0)**2)*(Vx/c(ta2))**2)/2/dh-1.0*clr/h-.018/max(h/rm*6,1)
    T2=T0+dh/CPA; P2=P0*(1+e*dh/CPA/T0)**ex; ch=h/ar; nb=max(int(round(2*np.pi*rm*sig/ch)),11); nv=int(round(nb*1.23))|1
    return dict(name=name,psi=ps,phi=ph,DF=DF,DFs=DFs,dH=dH,M1t=M1t,eta=e,h=h,rm=rm,rh=rm-h/2,rt=rt,chord=2*np.pi*rm*sig/nb,Nb=nb,Nv=nv,b1=np.degrees(np.arctan(tb1)),b2=np.degrees(np.arctan(tb2)),a1=np.degrees(np.arctan(ta1)),a2=np.degrees(np.arctan(ta2)),
      T1=T0,T2=T2,P1=P0,P2=P2,Ft=w*dh/U/nb,Fa=(P2-P0)*2*np.pi*rm*h/nb*R_,U=U,A=A)
def turb_stage(P0,T0,w,dh,U,rm2,Vx,R_,zw,ar,k,name):
    ps=dh/U**2; ph=Vx/U; ta2=(1-R_+ps/2)/ph; tb2=(ps/2-R_)/ph; tb3=(R_+ps/2)/ph; ta3=(ps/2+R_-1)/ph; c=lambda t:1/np.hypot(1,t); ex=G/(G-1)
    V2,W3=Vx/c(ta2),Vx/c(tb3); T2=T0-V2**2/2/CPG; M2=V2/np.sqrt(G*R*T2); T03=T0-dh/CPG; T3=T03-(Vx/c(ta3))**2/2/CPG; M3r=W3/np.sqrt(G*R*T3)
    s=lambda d:.04+.06*(d/100)**2; dg=lambda t:np.degrees(np.arctan(t)); aa=max(1/ar,.1)
    xn=(1+s(dg(ta2)+max(dg(ta3),0)))*(.993+.075*aa)-1; xr=(1+s(dg(tb2)+dg(tb3)))*(.975+.075*aa)-1
    e=1/(1+(xr*W3**2+xn*V2**2)/2/dh)-.008; P3=P0*max(1-dh/e/CPG/T0,.05)**ex; p3=P3*(T3/T03)**ex; h=w*R*T3/p3/Vx/2/np.pi/rm2
    ch=h/ar; nb=max(int(round(2*np.pi*rm2*2*c(tb3)**2*(tb2+tb3)/(zw*ch))),20); nv=int(round(nb*.83))|1
    return dict(name=name,psi=ps,phi=ph,eta=e,M2=M2,M3r=M3r,h=h,rm=rm2,rh=rm2-h/2,rt=rm2+h/2,chord=ch,Nb=nb,Nv=nv,b1=dg(tb2),b2=dg(tb3),a2=dg(ta2),a3=dg(ta3),T1=T0,T2=T03,P1=P0,P2=P3,Ft=w*dh/U/nb,Fa=2*np.pi*rm2*h/nb*(P0*.75-p3)*R_*.6,U=U,A=2*np.pi*rm2*h)
def blade_strength(s,om,rho,tc,K,shroud=0.):
    sc=rho*om**2*s['A']/2/np.pi*K*(1+shroud); t=tc*s['chord']; Z=.10*s['chord']*t*t*1.3   # A taper factor K; section modulus of a cambered solid section
    return sc/1e6,np.hypot(s['Ft'],s['Fa'])*s['h']/2/Z/1e6
FAC=np.array([1.,1.25,1.6,2.,2.5,3.1,3.9,4.9,6.2,8.,10.,12.5]); RBF=np.array([0.,.3,.6]); D1F=dict(fan=1.90,HPC=1.10,LPT=1.38)   # 1-D stress is raised by the largest 1-D/2-D gap found in ratio.py for each disk family
def disk_batch(specs,n=36):
    """all disks at once. spec: s,om,rho,ys,uts,Tb,Tr,rbmin,L,(E,al). For each: lightest web/bore on a small grid that meets yield 1.10 and 120 % burst; plane-stress FE in u(r), Thomas solve"""
    K=len(FAC)*len(RBF); m=len(specs); g=lambda f:np.repeat(np.array([f(q) for q in specs],float),K)
    F=np.tile(np.repeat(FAC,len(RBF)),m); RB=np.tile(np.tile(RBF,len(FAC)),m)
    rr=g(lambda q:max(q[0]['rh']-.012-.10*q[0]['h'],q[7]+.03)); rb0=g(lambda q:q[7]); rb=rb0+RB*(rr-rb0); L=g(lambda q:q[8]); om=g(lambda q:q[1]); rho=g(lambda q:q[2]); Tb=g(lambda q:q[5]); Tr=g(lambda q:q[6]); E=g(lambda q:q[9][0]); al=g(lambda q:q[9][1])
    pull=g(lambda q:q[0]['Nb']*q[0]['solid']*q[1]**2*q[0]['rm']); p=(pull+rho*2*np.pi*rr*L*.012*om**2*rr)/(2*np.pi*rr*L)
    tw=.0035*F; wb=np.maximum(np.minimum(np.minimum(tw*3.2,g(lambda q:q[11])),tw+.45*(rr-rb)),tw); hb=.18*(rr-rb); a=rb+hb; e=rr-.010; b=a+1.2*np.abs(wb-tw)/2; c=e-2.5*np.abs(L-tw)/2; bad=b>c; k=np.where(bad,np.maximum(e-a,1e-4)/np.maximum(b-a+e-c,1e-9),1.); lt,lr=(b-a)*k,(e-c)*k; b,c=a+lt,e-lr
    t=np.linspace(0,1,n+1)[:,None]; r=rb+(rr-rb)*t; mid=(r[1:]+r[:-1])/2; l=(rr-rb)/n; ss=lambda x:(lambda q:q*q*(3-2*q))(np.clip(x,0,1))
    hd=wb+(tw-wb)*ss((mid-a)/np.maximum(b-a,1e-6))+(L-tw)*ss((mid-c)/np.maximum(e-c,1e-6)); T=Tb+(Tr-Tb)*((mid-rb)/(rr-rb))**2; eth=al*(T-294.); nu=NU
    q=E/(1-nu*nu); w=hd*mid*l; bt=.5/mid; k00=q*w*(1/l**2+bt**2-2*nu*bt/l); k11=q*w*(1/l**2+bt**2+2*nu*bt/l); k01=q*w*(-1/l**2+bt**2); fb=rho*om*om*mid*w/2; ft=E/(1-nu)*eth*w
    d0=np.zeros_like(r); d0[:-1]+=k00; d0[1:]+=k11; f=np.zeros_like(r); f[:-1]+=fb+ft*(-1/l+bt); f[1:]+=fb+ft*(1/l+bt); f[-1]+=p*hd[-1]*rr
    for i in range(1,n+1): z=k01[i-1]/d0[i-1]; d0[i]=d0[i]-z*k01[i-1]; f[i]=f[i]-z*f[i-1]
    u=np.empty_like(r); u[n]=f[n]/d0[n]
    for i in range(n-1,-1,-1): u[i]=(f[i]-k01[i]*u[i+1])/d0[i]
    er=(u[1:]-u[:-1])/l-eth; eh=(u[1:]+u[:-1])*bt-eth; sr,sh=q*(er+nu*eh),q*(eh+nu*er); vm=np.sqrt(sr*sr-sr*sh+sh*sh)/1e6*g(lambda q:q[10]); mass=(rho*2*np.pi*mid*hd*l).sum(0); area=(hd*l).sum(0); sv=1.44*(om**2*rho*(mid**2*hd*l).sum(0)+p*rr*L)/area/1e6; out=[]
    for i,sp in enumerate(specs):
        z=slice(i*K,(i+1)*K); sf=(sp[3](T[:,z])/vm[:,z]).min(0); bu=.85*(sp[4](T[:,z])*(hd*l)[:,z]).sum(0)/area[z]/sv[z]; mg=np.minimum(sf/1.10,bu); fit=tw[z]<=sp[11]; mg=np.where(fit,mg,0.); ok=mg>=1; o=int(np.argmin(np.where(ok,mass[z],1e9)) if ok.any() else np.argmax(mg)); y=i*K+o
        out.append(dict(rb=rb[y],rr=rr[y],web=tw[y],bore=wb[y],hb=hb[y],rim=L[y],sf=float(sf[o]),burst=float(bu[o]),mass=float(mass[y]),peak=float(vm[:,z][:,o].max()),mg=float(mg[o]),p=float(p[y]),Tb=sp[5],Tr=sp[6],f=sp[10],mat='Ti-6Al-4V' if sp[2]<5000 else 'IN718',om=sp[1]))
    return out
def herm(x,n,l):         # exact place of a bearing or a mass inside a beam element
    x=float(np.clip(x,0,1))*n; e=min(int(x),n-1); t=x-e; return slice(2*e,2*e+4),np.array([1-3*t*t+2*t**3,l*(t-2*t*t+t**3),3*t*t-2*t**3,l*(t**3-t*t)])
def rotor_crit(D,d,L,masses,kb,E=200e9,rho=7900.,n=24):
    """undamped lateral critical speeds (rpm), beam on two springs with lumped rotor masses [(x/L,m)]"""
    l=L/n; I=np.pi/64*(D**4-d**4); m=rho*np.pi/4*(D*D-d*d); K=np.zeros((2*n+2,)*2); M=K.copy()
    k=E*I*np.array([[12,6*l,-12,6*l],[6*l,4*l*l,-6*l,2*l*l],[-12,-6*l,12,-6*l],[6*l,2*l*l,-6*l,4*l*l]])/l**3
    mm=m*np.array([[156,22*l,54,-13*l],[22*l,4*l*l,13*l,-3*l*l],[54,13*l,156,-22*l],[-13*l,-3*l*l,-22*l,4*l*l]])*l/420
    for e in range(n): q=slice(2*e,2*e+4); K[q,q]+=k; M[q,q]+=mm
    for x,ms in masses: q,v=herm(x,n,l); M[q,q]+=ms*np.outer(v,v)
    for x,kk in kb: q,v=herm(x,n,l); K[q,q]+=kk*np.outer(v,v)
    return np.sqrt(np.maximum(eigh(K,M,eigvals_only=True,subset_by_index=[0,3]),0))*60/2/np.pi
def engine(x,hpt,full=False):
    d=dict(zip(EN,x)); om1=2*np.pi*N1/60; om1r=2*np.pi*N1_RED/60; om2=2*np.pi*N_TO/60; om2r=2*np.pi*N_RED/60; g={}
    # fan
    p0,T0=101325.*.995,288.15; ex=3.5; rhf=d['fan_ht']*RT; Af=np.pi*(RT**2-rhf**2); rmf=np.sqrt((RT**2+rhf**2)/2); Ut=om1*RT
    Mx=.6
    for _ in range(30): Mx=WTOT*np.sqrt(T0)/(p0*Af)*np.sqrt(287/1.4)*(1+.2*Mx*Mx)**3
    T1=T0/(1+.2*Mx*Mx); Vxf=Mx*np.sqrt(1.4*287*T1); Mt=np.hypot(Vxf,Ut)/np.sqrt(1.4*287*T1)
    etf=.915-.10*max(Mt-1.35,0)-.25*max(d['fpr']-1.7,0)-.10*max(Mx-.62,0)                # A fan efficiency trend
    T13=T0*(1+(d['fpr']**(1/ex)-1)/etf); Pfan=WTOT*1005*(T13-T0)
    ct=NFAN*d['fan_c']/2/np.pi/RT; dhf=1005*(T13-T0); W1=np.hypot(Vxf,om1*rmf); W2=np.hypot(Vxf,om1*rmf-dhf/om1/rmf); sigf=NFAN*d['fan_c']/2/np.pi/rmf
    DFf=1-W2/W1+dhf/om1/rmf/2/sigf/W1
    # booster (3 stages) from fan exit to T25/P25
    st=[]; P,T=p0*d['fpr']*.99,T13; P25=101325*PR_B; dht=CPA*(T25-T13); Ub=om1*d['rb']
    if dht<=2e3: return (1e6,{}) if not full else (1e6,{},{})
    for i in range(3):
        s=comp_stage(P,T,W,dht/3,Ub,d['rb'],d['phib']*Ub*(1-.04*i),d['Rb'],d['sigb'],d['ARb'],om1,.0008,f'booster {i+1}'); st.append(s); P,T=s['P2'],s['T2']
    P25a=P*.99
    # HP compressor
    A=W*287*(T25*.96)/(P25*.87)/d['vci']; rti=np.sqrt(A/np.pi/(1-d['hc_ht']**2)); rmi=rti*(1+d['hc_ht'])/2; rmv=np.linspace(rmi,d['rce'],9); vx=np.linspace(d['vci'],d['vce'],9)
    w=1+d['sl']*np.linspace(-1,1,9); w=w*rmv**2; dhs=CPA*(T3-T25)*w/w.sum(); P,T=P25,T25; hc=[]
    for i in range(9):
        s=comp_stage(P,T,W,dhs[i],om2*rmv[i],rmv[i],vx[i],d['Rc'],d['sigc'],np.linspace(d['ARci'],d['ARce'],9)[i],om2,.00045,f'HPC {i+1}'); hc.append(s); P,T=s['P2'],s['T2']
    P3a=P; ehp=((P3a/P25)**(1/3.56)-1)/(T3/T25-1)
    # combustor
    dome=2*np.pi*(hpt['rm']+.01)*d['hburn']; vol=dome*d['lburn']*.75; Vref=W*.885*287*T3/P3/dome; dpb=.012+.00045*Vref**2/10+.018; heat=WF*LHV/vol/(P3/101325)/1e6   # MW/m3/atm
    # LPT
    w45=W*(1-F_PURGE*.0)+WF; T45=hpt['T41']-P_HPC/.99/CPG/hpt['wr'] ; T45=(T45*hpt['wr']*CPG+(w45-hpt['wr'])*CPA*(T3+40))/(hpt['wr']*CPG+(w45-hpt['wr'])*CPA); P45=hpt['P03']*.985
    PLP=(Pfan+W*dht)/.99; dhl=PLP/w45; rl=np.linspace(d['rli'],d['rle'],4); wl=rl**2/np.sum(rl**2); P,T=P45,T45; lt=[]
    for i in range(4):
        s=turb_stage(P,T,w45,dhl*wl[i],om1*rl[i],rl[i],d['vl']*(1+.04*i),d['Rl'],d['zwl'],np.linspace(d['ARli'],d['ARle'],4)[i],i,f'LPT {i+1}'); lt.append(s); P,T=s['P2'],s['T2']
    P5,T5=P,T
    # nozzles, static
    def noz(w,P,T,cp,gm):
        pr=P/101325; e=gm/(gm-1); crit=((gm+1)/2)**e; 
        if pr<=1: return 0.
        if pr<crit: return w*np.sqrt(2*cp*T*(1-pr**(-1/e)))
        Tt=T*2/(gm+1); V=np.sqrt(gm*287*Tt); pe=P/crit; return w*V+(pe-101325)*w*287*Tt/pe/V
    Fb=.985*noz(WTOT-W,p0*d['fpr']*.985,T13,1005,1.4); Fc=.985*noz(w45,P5*.985,T5,1150,1.333); F=Fb+Fc
    tsfc=WF/F*3600*9.80665
    # ---- strength
    ti_ys,ti_ut=(lambda T:TI(T)),(lambda T:TI(T)*1.08); ni=(ys_disk,uts_disk); m1=m2=0.; disks={}; bl={}
    tcf=.075; fs=dict(A=Af,Nb=NFAN,chord=d['fan_c']*.80,h=RT-rhf,Ft=WTOT*dhf/om1/rmf/NFAN,Fa=.6*(d['fpr']-1)*p0*Af/NFAN,rm=rmf,rh=rhf,rt=RT)
    sc,sb=blade_strength(fs,om1r,4430.,tcf,.62); bl['fan']=(sc,sb,TI(300)/(sc+sb)); fs['solid']=4430*.65*fs['chord']*tcf*.75*fs['chord']*fs['h']
    f3=dict(fs); f3['solid']=fs['solid']/FW; SP=[('fan',(f3,om1r,4430.,ti_ys,ti_ut,300.,300.,.07,d['fan_c']*.62/FW,(113e9,9e-6),D1F['fan'],d['fan_c']*.62/FW-.002))]; m1b=m1l=0
    for s in st: 
        s['solid']=4430*.68*s['chord']**2*.07*s['h']; sc,sb=blade_strength(s,om1r,4430.,.085,.70); bl[s['name']]=(sc,sb,TI(s['T2'])/(sc+sb)); m1b+=s['Nb']*s['solid']*1.3+4430*2*np.pi*s['rh']*.09*.008
    CR=[s['chord']*np.cos(np.radians((s['b1']+s['b2'])/2)) for s in hc]; CS=[s['chord']*np.cos(np.radians((s['a1']+s['a2'])/2)) for s in hc]; pit=[CR[i]/2+.012+CS[i]+CR[i+1]/2 for i in range(8)]; pit=[pit[0]]+pit+[pit[-1]]      # rotor spacing on each side of a stage
    for i,s in enumerate(hc):
        s['wmax']=min(pit[i],pit[i+1])-.003                             # neighbouring disk bores may not touch: 3 mm clear
        tir=s['T2']<600; rho=4430. if tir else 8221.; s['mat']='Ti-6Al-4V' if tir else 'IN718'; s['solid']=rho*.68*s['chord']**2*.07*s['h']; sc,sb=blade_strength(s,om2r,rho,.085,.68); ys=TI(s['T2']) if tir else float(ys_disk(s['T2'])); bl[s['name']]=(sc,sb,ys/(sc+sb))
        SP.append((s['name'],(s,om2r,rho,*((ti_ys,ti_ut) if tir else ni),s['T1']-40,s['T2'],.070,s['chord']*1.0,(105e9,9.5e-6) if tir else (175e9,14e-6),D1F['HPC'],s['wmax'])))
    for s in lt:
        s['solid']=8200*.62*s['chord']**2*.09*s['h']; sc,sb=blade_strength(s,om1r,8200.,.12,.62,.25); s['solid']*=1.25; Tb=s['T1']-.45*(s['T1']-s['T2'])*1.6-(45 if s['name'].endswith('1') else 0); s['Tmetal']=Tb; bl[s['name']]=(sc,sb,float(CR_L(Tb))/(sc+.5*sb)/1.0)
        SP.append((s['name'],(s,om1r,8221.,*ni,620.,820.,.09,min(s['chord']*1.1,.05),(178e9,14e-6),D1F['LPT'],.06)))
    disks=dict(zip([q[0] for q in SP],disk_batch([q[1] for q in SP]))); m1f=NFAN*fs['solid']*1.35+FW*disks['fan']['mass']; m2=sum(disks[s['name']]['mass']+s['Nb']*s['solid']*1.3 for s in hc); m1l=sum(disks[s['name']]['mass']+s['Nb']*s['solid']*1.3 for s in lt)
    # ---- shafts
    D,k=d['dlp'],d['klp']; Tq1=PLP/om1; tau1=16*Tq1/np.pi/D**3/(1-k**4)/1e6; Tq2=P_HPC/om2; Do=d['dhp']; di=Do-2*d['thp']; tau2=16*Tq2*Do/np.pi/(Do**4-di**4)/1e6
    # ---- axial layout, HPT rotor centre at y=0, flow +Y
    y=0; yN=-(hpt['cx']/2+.012+.034); yb=yN-.012; yd=yb-d['lburn']; yh=yd-.07; pos=[]
    for s in hc[::-1]:
        cs=s['chord']*np.cos(np.radians((s['a1']+s['a2'])/2)); cr=s['chord']*np.cos(np.radians((s['b1']+s['b2'])/2)); gp=.006; yh-=cs; s['y_stator']=yh+cs/2; yh-=gp+cr; s['y_rotor']=yh+cr/2; yh-=gp; s['cx_r'],s['cx_s']=cr,cs
    yh-=.17                                             # A gooseneck and frame
    for s in st[::-1]:
        cs=s['chord']*np.cos(np.radians((s['a1']+s['a2'])/2)); cr=s['chord']*np.cos(np.radians((s['b1']+s['b2'])/2)); yh-=cs; s['y_stator']=yh+cs/2; yh-=.010+cr; s['y_rotor']=yh+cr/2; yh-=.010; s['cx_r'],s['cx_s']=cr,cs
    yf=yh-.10-d['fan_c']*.35; yt=hpt['cx']/2+d['lgap']
    for s in lt:
        cr=s['chord']; cv=cr*1.1; s['y_vane']=yt+cv/2; yt+=cv+.012; s['y_rotor']=yt+cr/2; yt+=cr+.012; s['cx_r'],s['cx_s']=cr,cv
    Lsp=yt-yf; L1=yt+.02-(yf+.12); span2=(0.10)-(hc[0]['y_rotor']-.08)
    c1=rotor_crit(D,k*D,L1,[(0.,m1f),(.12,m1b),(.93,m1l)],[(.04,1.2e8*d['klpb']),(.17,1.2e8*d['klpb']),(1.,.8e8*d['klpb'])])
    cz=lambda yy:(yy-(hc[0]['y_rotor']-.08))/span2
    c2=rotor_crit(max(Do,.0)*1.55,di*1.55,span2,[(cz(s['y_rotor']),disks[s['name']]['mass']+s['Nb']*s['solid']*1.3) for s in hc]+[(cz(0),hpt['mass'])],[(0.,1.5e8*d['khpb']),(1.,1.0e8*d['khpb'])])  # A drum acts as a 1.55x larger tube
    bend1=[c for c in c1 if c>300]; bend2=[c for c in c2 if c>300]
    cm=lambda cs,lo,hi:min([ (c-hi)/hi if c>hi else (lo-c)/lo if c<lo else -min(c-lo,hi-c)/c for c in cs]); v1=cm(bend1,.20*N1,N1_RED); v2=cm(bend2,.60*N_TO,N_RED)     # from ground idle (A: 20 % N1, 60 % N2) to the red line
    # ---- constraints (margin >= 0)
    allc=st+hc
    g['thrust']=F/F_REQ-1; g['booster pressure']=P25a/P25-1; g['HPC pressure']=P3a/P3-1; g['diffusion factor']=(.50-max([s['DF'] for s in allc]+[s['DFs'] for s in allc]+[DFf]))/.5
    g['de Haller']=min(s['dH'] for s in allc)/.70-1; g['compressor tip Mach']=1-max(s['M1t'] for s in allc)/1.25; g['fan Mach']=min(1-Mt/1.55,1-Mx/.68); g['compressor reaction']=min(min(s['a1'] for s in allc)/40+.0,.3)
    g['LPT loading']=1-max(s['psi'] for s in lt)/2.0; g['LPT Mach']=1-max(max(s['M2'],s['M3r']) for s in lt)/.95; g['LPT flare']=1-np.degrees(np.arctan((lt[3]['rt']-lt[0]['rt'])/(lt[3]['y_rotor']-lt[0]['y_rotor'])))/27; g['LPT tip fits']=1-lt[3]['rt']/.72
    dst=lt[0]['y_vane']-hpt['cx']/2; hv=hpt['r']['h3']/2; g['HPT-LPT duct']=1-np.degrees(np.arctan(max(abs((lt[0]['rh'])-(hpt['rm']-hv)),abs(lt[0]['rt']-(hpt['rm']+hv)))/dst))/30   # wall slope limit
    g['combustor loading']=1-heat/75; g['combustor loss']=1-dpb/.055; g['burner length']=d['lburn']/d['hburn']/1.8-1
    for k_ in('fan','booster','HPC'): g[k_+' blade stress']=min(v[2] for n,v in bl.items() if n.startswith(k_))/1.5-1
    g['LPT blade creep']=min(v[2] for n,v in bl.items() if n.startswith('LPT'))/1.2-1
    for k_ in('fan','HPC','LPT'): g[k_+' disk']=min(min(v['sf']/1.10,v['burst']) for n,v in disks.items() if n.startswith(k_))-1
    g['LP shaft']=.577*1380/tau1/1.5-1                    # A 1380 MPa shaft steel, hot
    g['HP shaft']=.577*float(ys_disk(750.))/tau2/1.5-1; g['LP shaft fits']=(hpt['rb']-.004-D/2)/.02; g['LP critical speed']=v1-.15; g['HP critical speed']=v2-.15
    g['length']=1-Lsp/2.508; g['core fits']=1-(max(s['rt'] for s in hc)+.05)/.42; g['gooseneck']=1-np.degrees(np.arctan((st[-1]['rm']-hc[0]['rm'])/.17))/45; g['chord min']=min(s['chord'] for s in hc)/.016-1; g['last blade height']=hc[-1]['h']/.013-1
    g['EGT']=(950-(lt[0]['T2']-273.15))/950                # S TCDS take-off EGT limit 950 C
    mass=m1f+m1b+m1l+m2; pen=sum(max(-v,0) for v in g.values()); J=100*(tsfc/.373-1)+mass*.011+30*pen+(5*min(pen*10,1) if pen>0 else 0)+4*sum(s['Nb']+s['Nv'] for s in allc+lt)/3000
    if not full: return J,g
    return J,g,dict(F=F,Fb=Fb,Fc=Fc,tsfc=tsfc,T13=T13,Pfan=Pfan,PLP=PLP,Mt=Mt,Mx=Mx,Ut=Ut,etf=etf,DFf=DFf,booster=st,hpc=hc,lpt=lt,T45=T45,P45=P45,P5=P5,T5=T5,EGT=lt[0]['T2']-273.15,eta_hpc=ehp,eta_lpt=(1-T5/T45)/(1-(P5/P45)**((G-1)/G)),blades=bl,disks=disks,tau1=tau1,tau2=tau2,Tq1=Tq1,Tq2=Tq2,c1=c1,c2=c2,vib1=v1,vib2=v2,dpb=dpb,heat=heat,Vref=Vref,y_fan=yf,y_burner=(yd,yb),y_ngv=yN+.017,y_end=yt,len=Lsp,mass=mass,m1f=m1f,m1b=m1b,m1l=m1l,m2=m2,P25a=P25a,P3a=P3a,rhf=rhf,d=d,fan=fs,L1=L1,span2=span2)
def hpt_iface(xh):
    xh=pad(xh)
    J,g,r=evaluate(np.array(xh),True); d=dict(zip(NM,xh)); wr=W*(1-d['cool']-F_NGV-F_PURGE)+WF+W*F_NGV+.5*W*d['cool']
    return dict(rm=d['rm'],rh=r['rh'],rt=r['rt'],cx=d['cx'],T41=r['T41'],wr=wr,P03=P4*.98/r['PR'],mass=r['m_disk']+r['m_bl'],rb=d['rb'],r=r,g=g,d=d)
if __name__=='__main__':
    H=hpt_iface(json.load(open('opt_1.json'))['x']); J,g,r=engine([EB[n] for n in EN],H,True)
    print('J',J,{k:round(float(v),3) for k,v in g.items()}); print({k:(np.round(v,3) if np.ndim(v) else round(float(v),3)) for k,v in r.items() if isinstance(v,(int,float,np.floating,np.ndarray,tuple))})
    for s in r['booster']+r['hpc']+r['lpt']: print(s['name'],{k:round(float(s[k]),3) for k in s if k not in('name','mat','P1','P2','Ft','Fa')})
    print({k:(round(v['sf'],2),round(v['burst'],2),round(v['mass'],1)) for k,v in r['disks'].items()},{k:np.round(v,2).tolist() for k,v in r['blades'].items()})
    import time; t=time.time(); [engine([EB[n] for n in EN],H) for _ in range(5)]; print((time.time()-t)/5)
