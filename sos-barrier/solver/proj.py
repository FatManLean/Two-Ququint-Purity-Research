"""Matrix-free Clifford projector: E restricted to chosen columns S."""
from engine import *
import gc
def pmaps(p):
    m=[]
    for M in [((0,1),(1,0))]+[((1,0),(k,1)) for k in range(p)]:
        (a,b),(c,d)=M;m.append([((x*a+y*c)%p)*p+(x*b+y*d)%p for x in range(p) for y in range(p)])
    return np.array(m,np.int64)
@njit(parallel=True)
def expall(items,A,t,p,BN,om,w,repid,can,maps,cap,W,K,C,Z,cnt):
    n=len(items);q=len(maps)
    for u in prange(n*q):
        i=items[u//q];g=u%q;b=np.zeros(t,np.int64)
        for s in range(t): b[s]=maps[g,A[i,s]]
        isort(b,t);R,co=expand(b,t,p,BN,om);wr=w[R];o=np.argsort(wr);c=0
        for x in o:
            if abs(co[x])>1e-9:
                W[u,c]=wr[x];K[u,c]=can[R[x]];Z[u,c]=co[x];c+=1
        cnt[u]=c
@njit(parallel=True)
def trow(ci,cj,q,W,K,Z,cnt,repid,T3,T,scale):
    for c in prange(len(ci)):
        T[c,:]=0
        for g in range(q):
            a=ci[c]*q+g;b=cj[c]*q+g;u=0;v=0;na=cnt[a];nb=cnt[b]
            while u<na and v<nb:
                wa=W[a,u];wb=W[b,v]
                if wa<wb:u+=1
                elif wb<wa:v+=1
                else:
                    u2=u
                    while u2<na and W[a,u2]==wa:u2+=1
                    v2=v
                    while v2<nb and W[b,v2]==wa:v2+=1
                    k=repid[wa]
                    for x in range(u,u2):
                        r=Z[a,x].real;m=Z[a,x].imag;kx=K[a,x]
                        for y in range(v,v2): T[c,T3[k,kx,K[b,y]]]+=r*Z[b,y].real+m*Z[b,y].imag
                    u=u2;v=v2
        for j in range(T.shape[1]): T[c,j]*=scale
def capacity(p,t):
    best=1
    def rec(left,mx,parts,pr):
        nonlocal best
        if left==0: best=max(best,pr);return
        if parts==0:return
        for m in range(min(left,mx),0,-1): rec(left-m,m,parts-1,pr*comb(p+m-1,m))
    rec(t,t,p,1);return best
class Pass:
    def __init__(s,L):
        s.L=L;p,t=L.p,L.t;s.maps=pmaps(p);s.q=len(s.maps);s.cap=capacity(p,t);s.om=np.exp(2j*np.pi*np.arange(p)/p);s.scale=1/(s.q*float(p)**t)
        # classes grouped by weight representative, local indices
        s.kcls=[];off=0;pos=L.can
        for x in L.tab:
            m=0 if x.size==0 else len(np.unique(x));s.kcls.append(np.arange(off,off+m));off+=m
    def prepare(s,ki):
        L=s.L;items=L.lists[ki];n=len(items)*s.q
        s.W=s.K=s.Z=None;gc.collect()
        s.W=np.zeros((n,s.cap),np.int16);s.K=np.zeros((n,s.cap),np.int16);s.Z=np.zeros((n,s.cap),np.complex64 if 0 else np.complex128);s.cnt=np.zeros(n,np.int64)
        expall(items,L.M.a,L.t,L.p,L.BN,s.om,L.M.w,L.repid,L.can,s.maps,s.cap,s.W,s.K,0,s.Z,s.cnt)
        s.loc={int(v):i for i,v in enumerate(items)}
    def rows(s,cl,buf):
        ci=np.array([s.loc[int(v)] for v in s.L.cre[cl,0]]);cj=np.array([s.loc[int(v)] for v in s.L.cre[cl,1]]);T=buf[:len(cl)]
        trow(ci,cj,s.q,s.W,s.K,s.Z,s.cnt,s.L.repid,s.L.T3,T,s.scale);return T
def sizes(L):
    z=np.zeros(L.nc)
    cntk=np.bincount(L.repid,minlength=len(L.reps))
    for ki,x in enumerate(L.tab): z+=cntk[ki]*np.bincount(x.ravel(),minlength=L.nc)
    A=L.M.a[:,:L.t];f=[factorial(i) for i in range(16)]
    def mu(i):
        a=A[i];r=f[L.t];c=1
        for j in range(1,L.t):
            c=c+1 if a[j]==a[j-1] else 1
            if c>1:r/=c
        return r
    return z*np.array([mu(i)*mu(j) for i,j in L.cre],float)
def ecols(L,ncol,seed=0,chunk=256,log=lambda *a:None):
    P=Pass(L);p=L.p;nc=L.nc;sz=sizes(L);rng=np.random.default_rng(seed);S=np.sort(rng.choice(nc,min(ncol,nc),replace=False))
    k=p*(p+1);a=(p-1)/k;b=-(p+1)/k;den=(1-a)*(1-b);al=1/den;be=-(a+b)/den;ga=a*b/den
    buf=np.zeros((chunk,nc));X=np.zeros((nc,len(S)));t0=time.time()
    for ki in range(len(L.reps)):
        P.prepare(ki);idx=[i for i,s in enumerate(S) if s in set(P.kcls[ki])] if 0 else np.flatnonzero(np.isin(S,P.kcls[ki]))
        for o in range(0,len(idx),chunk):
            j=idx[o:o+chunk];T=P.rows(S[j],buf);X[:,j]=(T*sz[S[j]][:,None]/sz[None,:]).T    # self-adjointness
    log('columns of T',time.time()-t0)
    Y=np.zeros((nc,len(S)));trT=0.;trT2=0.
    for ki in range(len(L.reps)):
        P.prepare(ki);cl=P.kcls[ki];log('rep',ki,'of',len(L.reps),time.time()-t0)
        for o in range(0,len(cl),chunk):
            c=cl[o:o+chunk];T=P.rows(c,buf);Y[c]=T@X;trT+=T[np.arange(len(c)),c].sum();trT2+=float(sz[c]@((T*T)@(1/sz)))
            if (o//chunk)%40==0: log('  ',o,len(cl),time.time()-t0)
        np.savez(f'ck_{p}_{L.t}_{ki}.npz',Y=Y[cl],cl=cl,trT=trT,trT2=trT2,S=S)
    Y=al*Y+be*X;Y[S,np.arange(len(S))]+=ga
    return S,Y,al*trT2+be*trT+ga*nc,sz
if __name__=='__main__':
    p,t,nc=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);L=Level(p,t);print('classes',L.nc,'cap',capacity(p,t),flush=True)
    S,Y,tr,sz=ecols(L,nc,log=lambda *a:print(*a,flush=True));print('trace E',tr)
    try:
        E=np.load(f'lev_{p}_{t}.npz')['E'];print('check vs dense',abs(E[:,S]-Y).max())
    except Exception as e: print('no dense file')
    n,pr=rows(L);print('n E = n',abs(n@Y-n[S]).max()/abs(n).max(),'p E = p',abs(pr@Y-pr[S]).max()/abs(pr).max())
    sv=np.linalg.svd(Y*np.sqrt(sz)[:,None]/np.sqrt(sz[S]),compute_uv=False);r=round(tr);print('rank',(sv>1e-9*sv[0]).sum(),'sv near r',sv[max(0,r-2):r+3])
    np.savez(f'cols_{p}_{t}.npz',S=S,Y=Y.astype(np.float64),tr=tr,n=n,pr=pr,sz=sz)
