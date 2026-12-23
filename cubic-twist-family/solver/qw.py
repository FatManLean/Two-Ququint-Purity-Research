"""Exact arithmetic in Q(w), w = exp(2 pi i/5): elements a0 + a1 w + a2 w^2 + a3 w^3 (w^4 = -1-w-w^2-w^3)."""
from fractions import Fraction as Fr
import math, cmath
W=cmath.exp(2j*math.pi/5)
class QW:
    __slots__=('c',)
    def __init__(s,c=(0,0,0,0)): s.c=tuple(Fr(x) for x in c)
    @staticmethod
    def wpow(k):
        k%=5
        if k==4: return QW((-1,-1,-1,-1))
        v=[0,0,0,0];v[k]=1;return QW(v)
    def __add__(s,o): o=o if isinstance(o,QW) else QW((o,0,0,0));return QW(tuple(a+b for a,b in zip(s.c,o.c)))
    __radd__=__add__
    def __neg__(s): return QW(tuple(-a for a in s.c))
    def __sub__(s,o): return s+(-(o if isinstance(o,QW) else QW((o,0,0,0))))
    def __rsub__(s,o): return QW((o,0,0,0))-s
    def __mul__(s,o):
        if not isinstance(o,QW): return QW(tuple(a*Fr(o) for a in s.c))
        r=[Fr(0)]*8
        for i,a in enumerate(s.c):
            if a==0:continue
            for j,b in enumerate(o.c):
                if b: r[i+j]+=a*b
        # reduce w^4..w^7: w^5=1 -> w^5=1,w^6=w,w^7=w^2 ; w^4 = -(1+w+w^2+w^3)
        out=[r[0]+r[5],r[1]+r[6],r[2]+r[7],r[3]]
        return QW(out)+QW((-r[4],-r[4],-r[4],-r[4]))
    __rmul__=__mul__
    def conj(s):
        # w -> w^4, w^2 -> w^3, w^3 -> w^2
        a0,a1,a2,a3=s.c
        return QW((a0,0,0,0))+QW.wpow(4)*a1+QW.wpow(3)*a2+QW.wpow(2)*a3
    def gal(s,j):
        a=QW((s.c[0],0,0,0))
        for i in (1,2,3): a=a+QW.wpow(i*j)*s.c[i]
        return a
    def norm(s):
        r=s
        for j in (2,3,4): r=r*s.gal(j)
        assert r.c[1]==r.c[2]==r.c[3]==0;return r.c[0]
    def inv(s):
        n=s.norm();assert n!=0
        r=QW((1,0,0,0))
        for j in (2,3,4): r=r*s.gal(j)
        return r*(Fr(1)/n)
    def __truediv__(s,o): return s*(o.inv() if isinstance(o,QW) else Fr(1)/Fr(o))
    def iszero(s): return all(a==0 for a in s.c)
    def __eq__(s,o): o=o if isinstance(o,QW) else QW((o,0,0,0));return s.c==o.c
    def __complex__(s): return complex(sum(float(a)*W**i for i,a in enumerate(s.c)))
    def isreal(s): return s==s.conj()
    def __repr__(s): return 'QW(%s)'%(', '.join(str(a) for a in s.c))
    @staticmethod
    def approx(z,den=2**40):
        """element of Q(w) close to complex z: a0 + a1 w with rational a0,a1"""
        a1=Fr(round(z.imag/W.imag*den),den);a0=Fr(round((z.real-float(a1)*W.real)*den),den);return QW((a0,a1,0,0))
    @staticmethod
    def approx_real(x,den=2**40):
        """real element a + b (w + w^4) close to x: use b=0"""
        return QW((Fr(round(x*den),den),0,0,0))
def real_sign(x):
    """sign of a real element of Q(w) (lies in Q(sqrt5)): x = a + b*sqrt5"""
    assert x.isreal()
    # w + w^4 = (sqrt5-1)/2, w^2+w^3 = (-sqrt5-1)/2 ; real x = a0 + a1(w+w^4) + a2(w^2+w^3) with a1=a4',...
    a0,a1,a2,a3=x.c
    # real => coefficient pattern: x = a0 + a1 w + a2 w^2 + a3 w^3 with x = conj(x); express via sqrt5 numerically exact:
    # write x = p + q*sqrt5 by evaluating on the basis: use x and its Galois conjugate under w->w^2 (sqrt5 -> -sqrt5)
    y=x.gal(2);s=(x+y)*Fr(1,2);d=(x-y)*Fr(1,2)    # s rational (p), d = q*sqrt5
    assert s.c[1]==s.c[2]==s.c[3]==0
    p=s.c[0];q2=(d*d).c;assert q2[1]==q2[2]==q2[3]==0;q2=q2[0]   # d^2 = 5 q^2
    sd=0 if d.iszero() else (1 if complex(d).real>0 else -1)
    # sign of p + d where |d| = sqrt(q2)
    if sd==0: return (p>0)-(p<0)
    if p==0: return sd
    if (p>0)==(sd>0): return 1 if p>0 else -1
    return (1 if p>0 else -1) if p*p>q2 else (sd if p*p<q2 else 0)
if __name__=='__main__':
    import random
    for _ in range(200):
        a=QW([Fr(random.randint(-9,9),random.randint(1,5)) for _ in range(4)]);b=QW([Fr(random.randint(-9,9),random.randint(1,5)) for _ in range(4)])
        assert abs(complex(a*b)-complex(a)*complex(b))<1e-9 and abs(complex(a.conj())-complex(a).conjugate())<1e-9
        if not a.iszero(): assert abs(complex(a.inv())*complex(a)-1)<1e-9
        r=a*a.conj();assert r.isreal() and real_sign(r)>=0
        x=a+a.conj();sg=real_sign(x);v=complex(x).real;assert sg==(1 if v>1e-12 else -1 if v<-1e-12 else 0) or abs(v)<1e-9
    print('QW arithmetic self-test passed')
