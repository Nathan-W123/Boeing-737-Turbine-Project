"""Extra check, not used by the search: both shafts together with the rear HP bearing riding on the LP shaft. Undamped, no gyroscopic stiffening."""
from engine import *
def beam(D,d,L,n=30,E=200e9,rho=7900.):
    l=L/n; I=np.pi/64*(D**4-d**4); m=rho*np.pi/4*(D*D-d*d); K=np.zeros((2*n+2,)*2); M=K.copy()
    k=E*I*np.array([[12,6*l,-12,6*l],[6*l,4*l*l,-6*l,2*l*l],[-12,-6*l,12,-6*l],[6*l,2*l*l,-6*l,4*l*l]])/l**3; mm=m*np.array([[156,22*l,54,-13*l],[22*l,4*l*l,13*l,-3*l*l],[54,13*l,156,-22*l],[-13*l,-3*l*l,-22*l,4*l*l]])*l/420
    for e in range(n): q=slice(2*e,2*e+4); K[q,q]+=k; M[q,q]+=mm
    return K,M
def coupled(r,H,ground=False,n=30):
    d=r['d']; cz=lambda yy:(yy-(r['hpc'][0]['y_rotor']-.08))/r['span2']; y0=r['y_fan']+.12; L1=r['L1']; N=2*n+2; K=np.zeros((2*N,2*N)); M=K.copy()
    Do=d['dhp']; di=Do-2*d['thp']; a,b=beam(d['dlp'],d['klp']*d['dlp'],L1,n); K[:N,:N],M[:N,:N]=a,b; a,b=beam(Do*1.55,di*1.55,r['span2'],n); K[N:,N:],M[N:,N:]=a,b; hl,hh=(lambda x:herm(x,n,L1/n)),(lambda x:herm(x,n,r['span2']/n)); sh=lambda q:slice(q.start+N,q.stop+N)
    for x,m in((0.,r['m1f']),(.12,r['m1b']),(.93,r['m1l'])): (lambda q,v:M.__setitem__((q,q),M[q,q]+m*np.outer(v,v)))(*hl(x))
    for x,m in [(cz(s['y_rotor']),r['disks'][s['name']]['mass']+s['Nb']*s['solid']*1.3) for s in r['hpc']]+[(cz(0),H['mass'])]: (lambda q,v:M.__setitem__((sh(q),sh(q)),M[sh(q),sh(q)]+m*np.outer(v,v)))(*hh(x))
    for x,k in((.04,1.2e8),(.17,1.2e8),(1.,.8e8)): (lambda q,v:K.__setitem__((q,q),K[q,q]+k*d['klpb']*np.outer(v,v)))(*hl(x))
    K[N,N]+=1.5e8*d['khpb']; k=1.0e8*d['khpb']; b=np.zeros(2*N); b[2*N-2]=1.
    if not ground: q,v=hl((.10-y0)/L1); b[q]-=v
    K+=k*np.outer(b,b)
    w,V=eigh(K,M,subset_by_index=[0,6]); f=np.sqrt(np.maximum(w,0))*60/2/np.pi; hp=[float(v[N:]@M[N:,N:]@v[N:]/(v@M@v)) for v in V.T]; return f,hp
def report(r,H):
    for g in(True,False):
        f,hp=coupled(r,H,g); print('rear HP bearing on the frame' if g else 'rear HP bearing on the LP shaft',[(int(a),f'{100*b:.0f}% HP') for a,b in zip(f,hp)])
if __name__=='__main__':
    import sys; H=hpt_iface(json.load(open(sys.argv[1]))['x']); J,g,r=engine(np.array(json.load(open(sys.argv[2]))['x']),H,True); print('ranges LP',round(.2*N1),N1_RED,'HP',round(.6*N_TO),N_RED,'single',r['c1'][:3].round(),r['c2'][:3].round()); report(r,H)
