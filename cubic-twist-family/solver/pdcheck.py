import pickle, time
from fractions import Fraction as Fr
from qw import QW
SQ5=QW((-1,0,-2,-2))
def sign_real(x):
    """exact sign of a real element of Q(w); real elements are p + q*sqrt5"""
    assert x==x.conj(), 'not real'
    y=x.gal(2);s=(x+y)*Fr(1,2);d=(x-y)*Fr(1,2)
    assert s.c[1]==s.c[2]==s.c[3]==0
    p=s.c[0];q=-d.c[0]                 # d = q*sqrt5 = q*(-1-2w^2-2w^3)
    assert d==SQ5*q
    sp=(p>0)-(p<0);sq=(q>0)-(q<0)
    if sq==0: return sp
    if sp==0 or sp==sq: return sq if sp==0 else sp
    return sp if p*p>5*q*q else (sq if p*p<5*q*q else 0)
def ldl_pd(M):
    """exact: True iff Hermitian M (entries QW) is positive definite"""
    n=len(M);A=[row[:] for row in M]
    for k in range(n):
        d=A[k][k]
        if sign_real(d)<=0: return False
        di=d.inv()
        for i in range(k+1,n):
            if A[i][k].iszero(): continue
            f=A[i][k]*di
            for j in range(k+1,n):
                if not A[k][j].iszero(): A[i][j]=A[i][j]-f*A[k][j]
    return True
if __name__=='__main__':
    import numpy as np
    w=np.exp(2j*np.pi/5)
    # self-test on random matrices against numpy
    rng=np.random.default_rng(1);ok=0
    for trial in range(30):
        n=4;M=[[None]*n for _ in range(n)]
        for p in range(n):
            M[p][p]=QW((Fr(int(rng.integers(-5,30))),0,0,0))+SQ5*Fr(int(rng.integers(-5,5)))
            for q in range(p+1,n): z=QW(tuple(Fr(int(rng.integers(-3,4)),int(rng.integers(1,4))) for _ in range(4)));M[p][q]=z;M[q][p]=z.conj()
        Mc=np.array([[complex(x) for x in r] for r in M]);ev=np.linalg.eigvalsh(Mc)[0]
        if abs(ev)>1e-9: assert ldl_pd(M)==(ev>0);ok+=1
    print('LDL self-test agreed with numpy on',ok,'random cases')
    D=pickle.load(open('exact_v2_S.pkl','rb'));t0=time.time()
    res=[ldl_pd(D['S'][bi]) for bi in D['keep']]
    print('blocks positive definite: %d of %d  (%.1fs)'%(sum(res),len(res),time.time()-t0))
