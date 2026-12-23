"""Exact degree-8 certificate for P >= lam on z(s,t) = w^{f(s,t)} g(t).   usage: python3 twist_cert.py a,b,c,d [lam, default 49/625]"""
import sys, time, json, gzip, pickle
import numpy as np, scipy.linalg as sl
from fractions import Fraction as Fr
from collections import defaultdict
from math import factorial
from qw import QW
from v2sdp import Fam, grade, cwr
from v2fam import passes
f=tuple(int(a) for a in sys.argv[1].split(','));tag=''.join(map(str,f));t0=time.time()
LAM=Fr(sys.argv[2]) if len(sys.argv)>2 else Fr(49,625);assert LAM>=Fr(49,625);S=Fam(f,4);w=np.exp(2j*np.pi/5)
def log(*a): print(*a,'(%.0fs)'%(time.time()-t0),flush=True)
# ---- 1. exact class targets of P - lam N^4
def Fp(s,t): return (f[0]*s**3+f[1]*s*s*t+f[2]*s*t*t+f[3]*t**3)%5
pts=[(s,t) for s in range(5) for t in range(5)];Pc=defaultdict(lambda:[0]*5)
for u in pts:
    for v in pts:
        d=defaultdict(lambda:[0]*5)
        for (s,t) in pts:
            a=(s,t);b=((s+u[0]+v[0])%5,(t+u[1]+v[1])%5);c=((s+u[0])%5,(t+u[1])%5);e=((s+v[0])%5,(t+v[1])%5)
            d[(tuple(sorted((a[1],b[1]))),tuple(sorted((c[1],e[1]))))][(Fp(*a)+Fp(*b)-Fp(*c)-Fp(*e))%5]+=1
        for (I,J),x in d.items():
            for (K,L),y in d.items():
                acc=Pc[(tuple(sorted(I+L)),tuple(sorted(J+K)))]
                for i in range(5):
                    if x[i]:
                        for j in range(5):
                            if y[j]: acc[(i-j)%5]+=x[i]*y[j]
def toQW(cnt):
    q=QW()
    for k in range(5):
        if cnt[k]: q=q+QW.wpow(k)*int(cnt[k])
    return q
target=[QW() for _ in range(S.nc)]
for (I,J),cnt in Pc.items():
    if grade(I)!=grade(J): assert toQW(cnt).iszero();continue
    target[S.key[(I,J)]]=target[S.key[(I,J)]]+toQW(cnt)
def mono(A):
    r=factorial(len(A))
    for k in set(A): r//=factorial(A.count(k))
    return r
for I in cwr(5,4): target[S.key[(I,I)]]=target[S.key[(I,I)]]-LAM*(mono(I)*625)
# ---- 2. exact face: orthogonal complement of the minimizers' monomial vectors
good=[d for d in range(5) if passes(f[0],f[1],f[2],(f[3]+d)%5)] if LAM==Fr(49,625) else []
def nullspace_QW(rowsK,k):
    R=[[x.conj() for x in r] for r in rowsK];piv=[];r=0
    for c in range(k):
        p=next((i for i in range(r,len(R)) if not R[i][c].iszero()),None)
        if p is None:continue
        R[r],R[p]=R[p],R[r];inv=R[r][c].inv();R[r]=[x*inv for x in R[r]]
        for i in range(len(R)):
            if i!=r and not R[i][c].iszero(): fc=R[i][c];R[i]=[a-fc*b for a,b in zip(R[i],R[r])]
        piv.append(c);r+=1
    basis=[]
    for fc in [c for c in range(k) if c not in piv]:
        v=[QW() for _ in range(k)];v[fc]=QW((1,0,0,0))
        for i,pc in enumerate(piv): v[pc]=-R[i][fc]
        basis.append(v)
    return basis
blocks=[]
for (l,k,rows,cls) in S.blocks:
    K=[[QW.wpow(sum(d*a**3 for a in A)-sum(d*b**3 for b in B)) for (A,B) in rows] for d in good]
    blocks.append(dict(rows=rows,cls=cls,V=nullspace_QW(K,len(rows))))
keep=[i for i,b in enumerate(blocks) if b['V']]
log('cubic',f,' lambda',LAM,' minimizer cubics d =',good,' blocks kept',len(keep),' face sizes',sorted({len(blocks[i]['V']) for i in keep}))
# ---- 3. analytic centre of the dual on the face:  min c.x - sum log det(V^* M(x) V)
lam=float(LAM);c=S.pr-lam*S.n
def emb(x,j=1): return sum(float(a)*w**(i*j) for i,a in enumerate(x.c))
def cplx(M,j=1): return np.array([[emb(x,j) for x in r] for r in M])
Fs=[];Vc={}
for bi in keep:
    V=cplx(blocks[bi]['V']).T;Vc[bi]=V;Ve=np.block([[V.real,-V.imag],[V.imag,V.real]])
    Fs.append(np.einsum('ai,jab,bk->jik',Ve,S.F[bi],Ve,optimize=True))
def phi(x):
    v=c@x
    for F in Fs:
        C,info=sl.lapack.dpotrf(np.tensordot(x,F,1),lower=1)
        if info: return np.inf
        v-=2*np.log(np.diag(C)).sum()
    return v
rng=np.random.default_rng(0)
x=np.mean([S.value((lambda v:v/np.sqrt(5*np.sum(abs(v)**2)))(rng.normal(size=5)+1j*rng.normal(size=5))) for _ in range(3000)],axis=0)
ss=np.exp(np.linspace(-10,40,501));x=ss[int(np.argmin([phi(s*x) for s in ss]))]*x
for it in range(300):
    g=c.copy();H=np.zeros((len(c),len(c)))
    for F in Fs:
        G=np.tensordot(x,F,1);Ci=np.linalg.inv(np.linalg.cholesky(G));X=(Ci@F@Ci.T).reshape(len(c),-1);k=len(G);g-=X[:,::k+1].sum(1);H+=X@X.T
    dx=-np.linalg.lstsq(H,g,rcond=1e-13)[0];dec=-g@dx;f0=phi(x);st=1. if dec<.5 else 1/(1+np.sqrt(dec))
    while st>1e-12 and not (np.isfinite(phi(x+st*dx)) and phi(x+st*dx)<=f0+1e-12*abs(f0)): st*=.5
    x=x+st*dx
    if abs(dec)<1e-24 or st<=1e-12: break
log('dual centre: Newton iterations',it,' decrement %.1e'%dec)
Snum={}
for F,bi in zip(Fs,keep):
    Gi=np.linalg.inv(np.tensordot(x,F,1));m=Vc[bi].shape[1];Sb=Gi[:m,:m]+1j*Gi[m:,:m];Snum[bi]=(Sb+Sb.conj().T)/2
def Lnum(bi,E,j=1):
    V=Vc[bi] if j==1 else cplx(blocks[bi]['V'],j).T
    Q=V@E@V.conj().T;o=np.zeros(S.nc,complex);np.add.at(o,blocks[bi]['cls'].T.ravel(),Q.ravel());return o
tot=sum(Lnum(bi,Snum[bi]) for bi in keep);tg=np.array([emb(q) for q in target]);alpha=(np.vdot(tot,tg)/np.vdot(tot,tot)).real
mis=np.linalg.norm(alpha*tot-tg)/np.linalg.norm(tg);S1={bi:alpha*Snum[bi] for bi in keep}
log('scale %.6f  relative mismatch %.1e  smallest Gram eigenvalue %.4f'%(alpha,mis,min(np.linalg.eigvalsh(S1[bi])[0] for bi in keep)))
# ---- 4. second embedding w -> w^2: min-norm Hermitian solution
cols=[];idx=[]
for bi in keep:
    m=len(blocks[bi]['V'])
    for p in range(m):
        E=np.zeros((m,m),complex);E[p,p]=1;cols.append(Lnum(bi,E,2));idx.append((bi,p,p,1))
        for q in range(p+1,m):
            E=np.zeros((m,m),complex);E[p,q]=1;E[q,p]=1;cols.append(Lnum(bi,E,2));idx.append((bi,p,q,1))
            E=np.zeros((m,m),complex);E[p,q]=1j;E[q,p]=-1j;cols.append(Lnum(bi,E,2));idx.append((bi,p,q,1j))
A=np.array(cols).T;Ar=np.vstack([A.real,A.imag]);t2=np.array([emb(q,2) for q in target]);br=np.concatenate([t2.real,t2.imag])
sol=np.linalg.lstsq(Ar,br,rcond=None)[0];S2={bi:np.zeros_like(S1[bi]) for bi in keep}
for v,(bi,p,q,u) in zip(sol,idx):
    S2[bi][p,q]+=u*v
    if p!=q: S2[bi][q,p]+=np.conj(u)*v
log('second embedding residual %.1e'%np.linalg.norm(Ar@sol-br))
# ---- 5. rational rounding matched in both embeddings
B4=np.array([[(w**(i*j)).real for i in range(4)] for j in (1,2)]+[[(w**(i*j)).imag for i in range(4)] for j in (1,2)]);B4i=np.linalg.inv(B4);DEN=2**52
def mk(z1,z2): return QW(tuple(Fr(int(round(v*DEN)),DEN) for v in B4i@np.array([z1.real,z2.real,z1.imag,z2.imag])))
def mkreal(x1,x2):
    p=(x1+x2)/2;q=(x1-x2)/(2*np.sqrt(5));return QW((Fr(int(round(p*DEN)),DEN),0,0,0))+QW((-1,0,-2,-2))*Fr(int(round(q*DEN)),DEN)
Sx={}
for bi in keep:
    m=len(S1[bi]);M=[[None]*m for _ in range(m)]
    for p in range(m):
        M[p][p]=mkreal(S1[bi][p,p].real,S2[bi][p,p].real)
        for q in range(p+1,m): z=mk(S1[bi][p,q],S2[bi][p,q]);M[p][q]=z;M[q][p]=z.conj()
    Sx[bi]=M
def matmul(X,Y): return [[sum((X[i][l]*Y[l][j] for l in range(len(Y)) if not X[i][l].iszero()),QW()) for j in range(len(Y[0]))] for i in range(len(X))]
def classsum(bi,Sm):
    Vt=blocks[bi]['V'];k=len(Vt[0]);m=len(Vt);Vk=[[Vt[a][i] for a in range(m)] for i in range(k)];Vh=[[Vk[j][i].conj() for j in range(k)] for i in range(m)]
    Q=matmul(matmul(Vk,Sm),Vh);cl=blocks[bi]['cls'];out={}
    for i in range(k):
        for j in range(k): cc=int(cl[i,j]);out[cc]=out.get(cc,QW())+Q[j][i]
    return out
def residual():
    res=list(target)
    for bi in keep:
        for cc,v in classsum(bi,Sx[bi]).items(): res[cc]=res[cc]-v
    return res
res=residual();log('rounded: max residual coordinate %.1e'%max(abs(float(a)) for r in res for a in r.c))
# ---- 6. exact minimum-norm correction
unit=[QW((1,0,0,0)),QW((-1,0,-2,-2))];zun=[QW.wpow(k) for k in range(4)];cl_=[];ci=[]
for bi in keep:
    m=len(Sx[bi])
    for p in range(m):
        for u in unit:
            E=[[QW() for _ in range(m)] for _ in range(m)];E[p][p]=u;cs=classsum(bi,E);cl_.append([a for cc in range(S.nc) for a in cs.get(cc,QW()).c]);ci.append((bi,p,p,u))
        for q in range(p+1,min(m,p+3)):
            for u in zun:
                E=[[QW() for _ in range(m)] for _ in range(m)];E[p][q]=u;E[q][p]=u.conj();cs=classsum(bi,E);cl_.append([a for cc in range(S.nc) for a in cs.get(cc,QW()).c]);ci.append((bi,p,q,u))
Af=np.array([[float(v) for v in col] for col in cl_]).T;rk=np.linalg.matrix_rank(Af,1e-9);_,_,rp=sl.qr(Af.T,pivoting=True,mode='economic');R_=sorted(rp[:rk])
bq=[a for r in res for a in r.c];AR=[[cl_[j][i] for j in range(len(cl_))] for i in R_]
Mx=[[sum((a*b for a,b in zip(AR[p],AR[q]) if a and b),Fr(0)) for q in range(rk)]+[bq[R_[p]]] for p in range(rk)]
for c_ in range(rk):
    p=next(i for i in range(c_,rk) if Mx[i][c_]!=0);Mx[c_],Mx[p]=Mx[p],Mx[c_];iv=1/Mx[c_][c_];Mx[c_]=[v*iv for v in Mx[c_]]
    for i in range(rk):
        if i!=c_ and Mx[i][c_]!=0: fc=Mx[i][c_];Mx[i]=[a-fc*b for a,b in zip(Mx[i],Mx[c_])]
yv=[Mx[i][-1] for i in range(rk)];sol=[sum((AR[p][j]*yv[p] for p in range(rk) if AR[p][j]),Fr(0)) for j in range(len(cl_))]
for j,val in enumerate(sol):
    if val==0:continue
    bi,p,q,u=ci[j]
    if p==q: Sx[bi][p][p]=Sx[bi][p][p]+u*val
    else: z=u*val;Sx[bi][p][q]=Sx[bi][p][q]+z;Sx[bi][q][p]=Sx[bi][q][p]+z.conj()
ok=all(r.iszero() for r in residual());log('rank %d  max correction %.1e  exact identity holds: %s'%(rk,max(abs(float(v)) for v in sol),ok))
assert ok
# ---- 7. exact positivity
SQ5=QW((-1,0,-2,-2))
def sign_real(x):
    y=x.gal(2);s=(x+y)*Fr(1,2);d=(x-y)*Fr(1,2);p=s.c[0];q=-d.c[0];assert d==SQ5*q
    sp,sq=(p>0)-(p<0),(q>0)-(q<0)
    if sq==0: return sp
    if sp==0 or sp==sq: return sq if sp==0 else sp
    return sp if p*p>5*q*q else (sq if p*p<5*q*q else 0)
def ldl_pd(M):
    n=len(M);A_=[r[:] for r in M]
    for k in range(n):
        if sign_real(A_[k][k])<=0: return False
        di=A_[k][k].inv()
        for i in range(k+1,n):
            if A_[i][k].iszero(): continue
            fct=A_[i][k]*di
            for j in range(k+1,n):
                if not A_[k][j].iszero(): A_[i][j]=A_[i][j]-fct*A_[k][j]
    return True
npd=sum(ldl_pd(Sx[bi]) for bi in keep);log('exact LDL*: %d of %d Gram matrices positive definite'%(npd,len(keep)));assert npd==len(keep)
# ---- 8. export
q=lambda x:[str(a) for a in x.c]
out=dict(cubic=list(f),cubic_meaning="f(s,t) = c0 s^3 + c1 s^2 t + c2 s t^2 + c3 t^3 over F_5",lam=str(LAM),
 field_basis="elements of Q(w), w = exp(2 pi i/5), stored as [a0,a1,a2,a3] meaning a0 + a1 w + a2 w^2 + a3 w^3",
 monomials="row (A,B) is m = prod_{a in A} g(a) * prod_{b in B} conj(g(b)), A and B multisets over {0..4} with |A|+|B| = 4",
 group="g ranges over the 10 maps g(t) -> g(t+a) and g(t) -> conj(g(a-t)), a in F_5",
 blocks=[dict(rows=[[list(A),list(B)] for (A,B) in blocks[bi]['rows']],V=[[q(x) for x in v] for v in blocks[bi]['V']],S=[[q(x) for x in r] for r in Sx[bi]]) for bi in keep])
gzip.open('twist_%s.json.gz'%tag,'wt').write(json.dumps(out,separators=(',',':')));log('wrote twist_%s.json.gz'%tag)
