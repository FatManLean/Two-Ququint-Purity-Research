"""5-dim family through an irreducible-cubic minimizer: z(x,y) = w^{f(x,y)} g(y)."""
import numpy as np, itertools as it
from scipy.optimize import minimize
w5=np.exp(2j*np.pi/5);P5=range(5);pts=[(x,y) for x in P5 for y in P5]
def passes(A,B,C,D): return all(((6*A*i+2*B*j)*(2*C*i+6*D*j)-(2*B*i+2*C*j)**2)%5 for i,j in pts if i or j)
def roots(A,B,C,D): return sum((A*i**3+B*i*i+C*i+D)%5==0 for i in P5)+(A%5==0)
cub=[c for c in it.product(P5,repeat=4) if passes(*c)]
X=np.arange(25);U,V=np.meshgrid(np.arange(25),np.arange(25),indexing='ij')
def addi(a,b): return ((a//5+b//5)%5)*5+(a%5+b%5)%5
I0=X[None,None,:];IUV=addi(addi(U,V)[:,:,None],X[None,None,:]);IU=addi(U[:,:,None],X);IV=addi(V[:,:,None],X)
def P(z):
    R=(z[I0]*z[IUV]*np.conj(z[IU]*z[IV])).sum(2);return (abs(R)**2).sum()/np.vdot(z,z).real**4
def fam(c):
    A,B,C,D=c;ph=np.array([w5**((A*x**3+B*x*x*y+C*x*y*y+D*y**3)%5) for x,y in pts]);yy=np.array([y for x,y in pts]);return ph,yy
if __name__=='__main__':
    for typ in (0,3):
        c=next(c for c in cub if roots(*c)==typ);ph,yy=fam(c);rng=np.random.default_rng(1);vals=[];mins=[]
        f=lambda r:P(ph*(r[:5]+1j*r[5:])[yy])
        for s in range(200):
            res=minimize(f,rng.normal(size=10),method='L-BFGS-B',options={'maxiter':3000,'ftol':1e-16,'gtol':1e-13});vals.append(res.fun)
            if res.fun<0.07840001:
                g=res.x[:5]+1j*res.x[5:];g/=np.linalg.norm(g);j=np.argmax(abs(g));g*=abs(g[j])/g[j]
                if not any(abs(abs(np.vdot(h,g))-1)<1e-6 for h in mins): mins.append(g)
        vals=np.sort(vals);print('cubic',c,'(%d roots): lowest local minima'%typ,np.round(vals[:6],9),' hits at 49/625:',(abs(vals-0.0784)<1e-8).sum(),'/200  distinct minimizers',len(mins),' below 49/625:',(vals<0.0784-1e-9).sum())
        for g in mins[:12]: print('    |g| =',np.round(abs(g),4))
