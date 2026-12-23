import numpy as np, pickle, time
from fractions import Fraction as Fr
from qw import QW
D=pickle.load(open('exact_v2_setup.pkl','rb'));blocks=D['blocks'];target=D['target'];nc=D['nc']
F=pickle.load(open('dual_face.pkl','rb'));keep=F['keep'];t0=time.time()
w=np.exp(2j*np.pi/5)
def emb(x,j): return sum(float(a)*w**(i*j) for i,a in enumerate(x.c))
def cplx(M,j): return np.array([[emb(x,j) for x in r] for r in M])
S1={bi:2.0*Sb for bi,Sb in zip(keep,F['S'])}
# ---- numerical sigma2 solution: min-norm Hermitian S2 with L2(S2)=sigma2(target)
cols=[];idx=[]
for bi in keep:
    V=cplx(blocks[bi]['V'],2).T;m=V.shape[1];cls=blocks[bi]['cls']
    def L(E):
        Q=V@E@V.conj().T;o=np.zeros(nc,complex);np.add.at(o,cls.T.ravel(),Q.ravel());return o
    for p in range(m):
        E=np.zeros((m,m),complex);E[p,p]=1;cols.append(L(E));idx.append((bi,p,p,1))
        for q in range(p+1,m):
            E=np.zeros((m,m),complex);E[p,q]=1;E[q,p]=1;cols.append(L(E));idx.append((bi,p,q,1))
            E=np.zeros((m,m),complex);E[p,q]=1j;E[q,p]=-1j;cols.append(L(E));idx.append((bi,p,q,1j))
A=np.array(cols).T;Ar=np.vstack([A.real,A.imag]);t2=np.array([emb(x,2) for x in target]);br=np.concatenate([t2.real,t2.imag])
sol,*_=np.linalg.lstsq(Ar,br,rcond=None);print('sigma2 system residual %.2e, solution norm %.2e'%(np.linalg.norm(Ar@sol-br),np.linalg.norm(sol)))
S2={bi:np.zeros_like(S1[bi]) for bi in keep}
for v,(bi,p,q,u) in zip(sol,idx):
    S2[bi][p,q]+=u*v
    if p!=q: S2[bi][q,p]+=np.conj(u)*v
# ---- combine embeddings: x = a0+a1 w+a2 w^2+a3 w^3 with sigma1(x)=z1, sigma2(x)=z2
B=np.array([[ (w**(i*j)).real for i in range(4)] for j in (1,2)]+[[ (w**(i*j)).imag for i in range(4)] for j in (1,2)])
Binv=np.linalg.inv(B)
DEN=2**52
def mk(z1,z2):
    a=Binv@np.array([z1.real,z2.real,z1.imag,z2.imag]);return QW(tuple(Fr(int(round(x*DEN)),DEN) for x in a))
def mkreal(x1,x2):   # real element p+q*sqrt5 ; sigma1(sqrt5)=sqrt5, sigma2(sqrt5)=-sqrt5 ; sqrt5 = -1-2w^2-2w^3
    p=(x1+x2)/2;q=(x1-x2)/(2*np.sqrt(5));return QW((Fr(int(round(p*DEN)),DEN),0,0,0))+QW((-1,0,-2,-2))*Fr(int(round(q*DEN)),DEN)
Sx={}
for bi in keep:
    m=len(S1[bi]);M=[[None]*m for _ in range(m)]
    for p in range(m):
        M[p][p]=mkreal(S1[bi][p,p].real,S2[bi][p,p].real)
        for q in range(p+1,m): z=mk(S1[bi][p,q],S2[bi][p,q]);M[p][q]=z;M[q][p]=z.conj()
    Sx[bi]=M
def matmul(A,B_): return [[sum((A[i][l]*B_[l][j] for l in range(len(B_)) if not A[i][l].iszero()),QW()) for j in range(len(B_[0]))] for i in range(len(A))]
def classsum(bi,Sm):
    Vt=blocks[bi]['V'];k=len(Vt[0]);m=len(Vt);Vk=[[Vt[a][i] for a in range(m)] for i in range(k)]
    Vh=[[Vk[j][i].conj() for j in range(k)] for i in range(m)]
    Q=matmul(matmul(Vk,Sm),Vh);cls=blocks[bi]['cls'];out={}
    for i in range(k):
        for j in range(k): c=int(cls[i,j]);out[c]=out.get(c,QW())+Q[j][i]
    return out
res=list(target)
for bi in keep:
    for c,v in classsum(bi,Sx[bi]).items(): res[c]=res[c]-v
print('exact residual: max coordinate %.3e  (%.0fs)'%(max(abs(float(a)) for r in res for a in r.c),time.time()-t0),flush=True)
# ---- exact minimum-norm correction (columns: Hermitian unit perturbations)
unit=[QW((1,0,0,0)),QW((-1,0,-2,-2))];zun=[QW.wpow(k) for k in range(4)]
cl=[];ci=[]
for bi in keep:
    m=len(Sx[bi])
    for p in range(m):
        for ui,u in enumerate(unit):
            E=[[QW() for _ in range(m)] for _ in range(m)];E[p][p]=u;cs=classsum(bi,E)
            cl.append([a for c in range(nc) for a in cs.get(c,QW()).c]);ci.append((bi,p,p,u))
        for q in range(p+1,min(m,p+3)):
            for u in zun:
                E=[[QW() for _ in range(m)] for _ in range(m)];E[p][q]=u;E[q][p]=u.conj();cs=classsum(bi,E)
                cl.append([a for c in range(nc) for a in cs.get(c,QW()).c]);ci.append((bi,p,q,u))
import scipy.linalg as sl
Af=np.array([[float(x) for x in c] for c in cl]).T;rk=np.linalg.matrix_rank(Af,1e-9);_,_,rp=sl.qr(Af.T,pivoting=True,mode='economic');R_=sorted(rp[:rk])
bq=[a for r in res for a in r.c];AR=[[cl[j][i] for j in range(len(cl))] for i in R_]
M=[[sum((a*b for a,b in zip(AR[p],AR[q]) if a and b),Fr(0)) for q in range(rk)] for p in range(rk)];Mx=[row[:]+[bq[i]] for row,i in zip(M,R_)]
for c_ in range(rk):
    p=next(i for i in range(c_,rk) if Mx[i][c_]!=0);Mx[c_],Mx[p]=Mx[p],Mx[c_];iv=Fr(1)/Mx[c_][c_];Mx[c_]=[x*iv for x in Mx[c_]]
    for i in range(rk):
        if i!=c_ and Mx[i][c_]!=0: fc=Mx[i][c_];Mx[i]=[a-fc*b for a,b in zip(Mx[i],Mx[c_])]
y=[Mx[i][-1] for i in range(rk)];sol=[sum((AR[p][j]*y[p] for p in range(rk) if AR[p][j]),Fr(0)) for j in range(len(cl))]
print('rank',rk,' max |correction| %.3e'%max(abs(float(v)) for v in sol),flush=True)
for j,val in enumerate(sol):
    if val==0:continue
    bi,p,q,u=ci[j]
    if p==q: Sx[bi][p][p]=Sx[bi][p][p]+u*val
    else: z=u*val;Sx[bi][p][q]=Sx[bi][p][q]+z;Sx[bi][q][p]=Sx[bi][q][p]+z.conj()
res=list(target)
for bi in keep:
    for c,v in classsum(bi,Sx[bi]).items(): res[c]=res[c]-v
print('exact identity holds:',all(r.iszero() for r in res),'(%.0fs)'%(time.time()-t0),flush=True)
pickle.dump(dict(keep=keep,S=Sx),open('exact_v2_S.pkl','wb'))
