"""Skin points of the drawn blade, from its own sizes: (span share v, camber share u, side +1 back / -1 hollow side)."""
import re,math
def P(f): return {m[1]:float(m[2]) for m in re.finditer(r'param (\w+)(?:: \w+)? = (-?[\d.]+)',open(f).read())}
class Blade:
    def __init__(s,f): s.b=P(f)
    def mix(s,v,n): a,b,c=[s.b[f'{n}_{q}'] for q in('hub','mid','tip')]; return a*(1-v)*(1-2*v)+b*4*v*(1-v)+c*v*(2*v-1)
    def sec(s,v,u):
        b=s.b; ti,to=[math.tan(math.radians(s.mix(v,n))) for n in('in','out')]; ch=b['cax']*(1+(b['taper']-1)*v); tn=b['turn']; kx=tn*ch*ti; ex=kx-(1-tn)*ch*to; ky=tn*ch
        x=s.mix(v,'stack')+2*u*(1-u)*kx+u*u*ex; y=s.mix(v,'axial')-ch/2+2*u*(1-u)*ky+u*u*ch; dx=2*(1-2*u)*kx+2*u*ex; dy=2*(1-2*u)*ky+2*u*ch; L=math.hypot(dx,dy); return x,y,dx/L,dy/L
    def half(s,v,u):
        b=s.b; q=math.sqrt(u); t=b['t_hub']+(b['t_tip']-b['t_hub'])*v; return 5*t*(.2969*q-.126*q*q-.3516*q**4+.2843*q**6-.1036*q**8)+b['t_edge']/2*q*q
    def room(s,v,u): return max(.4,s.half(v,u)-s.b['wall']-(s.b['wall_tip']-s.b['wall'])*min(1,v))
    def at(s,v,u,side,inner=False):
        x,y,tx,ty=s.sec(v,u); h=side*(s.room(v,u) if inner else s.half(v,u)); return [x+h*ty,y-h*tx,s.b['r_hub']+v*(s.b['r_tip']-s.b['r_hub'])]
    def arc(s,v,u,side,n=400):
        L=0; p=s.at(v,0,side)
        for k in range(1,n+1): q=s.at(v,u*k/n,side); L+=math.dist(p,q); p=q
        return L
