"""2-D finite-element recheck of every fan, compressor and LP turbine disk that the engine model sized with the quick 1-D method"""
from engine import *; from fefast import axisym; from fe2d import surface_sf
def check(r,nr=120,nz=16):
    out={}
    for n,k in r['disks'].items():
        d=(k['rb'],k['bore'],k['hb'],k['web'],k['rim'],k['rr'],1.2,0.); r2=rgrid(d,nr); T=k['Tb']+(k['Tr']-k['Tb'])*((r2-d[0])/(d[5]-d[0]))**2; ti=k['mat'].startswith('Ti'); ys=TI if ti else ys_disk
        E_,al=((113e9,9e-6) if n=='fan' else (105e9,9.5e-6)) if ti else ((178e9,14e-6) if n.startswith('LPT') else (175e9,14e-6))
        F=axisym(r2,disk_profile(d,r2)/2,k['om'],k['p'],T,E=E_,al=al,nz=nz,rho=4430. if ti else 8221.,grade=1.6); out[n]=dict(sf2D=float(surface_sf(F,nr,nz,ys,k['Tb'])),sf1D=float(k['sf']*k['f']),burst=float(k['burst']))
    return out
if __name__=='__main__':
    import sys
    H=hpt_iface(json.load(open('hpt_best.json'))['x']); J,g,r=engine(np.array(json.load(open('eng_best.json'))['x']),H,True)
    for n,v in check(r).items(): print(n,{k:round(x,3) for k,x in v.items()},'ratio 1D/2D',round(v['sf1D']/v['sf2D'],3))
