"""Degree-8 moment relaxation of min P on a 'monomial' subspace E of C^25.

E is spanned by coordinate vectors e_j = sum_{(x,e) in coords[j]} zeta15^e |x>, with disjoint supports.
psi = sum_j alpha_j e_j.  Symmetries: maps alpha -> T alpha with (T alpha)_{pi(j)} = zeta15^{chi_j} alpha_j
(or conj(alpha_j) if conj) that preserve P and N.  Points x are indexed 5*s+t for (s,t) in F_5^2.
"""
import numpy as np, itertools as it, time, math
from collections import defaultdict
import scipy.linalg as sl
Z15=np.exp(2j*np.pi/15)
pts=[(s,t) for s in range(5) for t in range(5)]
def padd(a,b): return 5*((a//5+b//5)%5)+(a%5+b%5)%5
def multisets(k,t): return list(it.combinations_with_replacement(range(k),t))

class Sub:
    def __init__(s,coords,gens,log=print):
        s.coords=coords;s.k=k=len(coords);t0=time.time()
        s.j_of=-np.ones(25,int);s.e_of=np.zeros(25,int)
        for j,c in enumerate(coords):
            for (x,e) in c: assert s.j_of[x]<0;s.j_of[x]=j;s.e_of[x]=e%15
        s.size=np.array([len(c) for c in coords])
        # ---- exact P coefficients: (A,B) -> counts of zeta15^m
        P=defaultdict(lambda:np.zeros(15,np.int64))
        for u in range(25):
            for v in range(25):
                R=defaultdict(lambda:np.zeros(15,np.int64))
                for x in range(25):
                    a,b,c,d=x,padd(padd(x,u),v),padd(x,u),padd(x,v)
                    if min(s.j_of[a],s.j_of[b],s.j_of[c],s.j_of[d])<0: continue
                    key=(tuple(sorted((s.j_of[a],s.j_of[b]))),tuple(sorted((s.j_of[c],s.j_of[d]))))
                    R[key][(s.e_of[a]+s.e_of[b]-s.e_of[c]-s.e_of[d])%15]+=1
                items=list(R.items())
                for (I,J),x1 in items:
                    for (K,L),x2 in items:
                        acc=P[(tuple(sorted(I+L)),tuple(sorted(J+K)))]
                        acc+=np.array([np.dot(x1,np.roll(x2,m)) for m in range(15)])  # sum_{i-j=m} x1_i x2_j
        s.P={key:v for key,v in P.items() if v.any()}
        # ---- monomial pairs and relations
        s.M4=multisets(k,4);s.mi={A:i for i,A in enumerate(s.M4)};nM=len(s.M4)
        NP=nM*nM
        def pid(A,B): return s.mi[A]*nM+s.mi[B]
        rep=-np.ones(NP,np.int64);rc=np.zeros(NP,np.int64);rs=np.zeros(NP,np.int8)   # y(m)=z^rc * (y(rep) or conj)
        cons=defaultdict(list)      # rep -> list of (c,s): y(r) = z^c T_s(y(r))
        gl=[]
        for (perm,chi,cj) in gens:
            perm=np.array(perm);chi=np.array(chi)%15;inv=np.argsort(perm)
            gl.append((perm,chi,cj,inv))
        def images(A,B):
            out=[]
            for (perm,chi,cj,inv) in gl:
                # L(a^A abar^B) = z^{chi(inv A)-chi(inv B)} L(a^{inv A} abar^{inv B})  (conj: swap)
                iA=tuple(sorted(inv[list(A)]));iB=tuple(sorted(inv[list(B)]))
                c=(int(chi[list(iA)].sum())-int(chi[list(iB)].sum()))%15
                out.append(((iB,iA) if cj else (iA,iB),c,0))
            out.append(((B,A),0,1))       # Hermitian: y(B,A)=conj y(A,B)
            return out
        reps=[]
        for A in s.M4:
            for B in s.M4:
                m0=pid(A,B)
                if rep[m0]>=0: continue
                rep[m0]=m0;rc[m0]=0;rs[m0]=0;reps.append(m0);stack=[(A,B)]
                while stack:
                    (a,b)=stack.pop();m=pid(a,b);c1,s1=rc[m],rs[m]
                    for ((a2,b2),c,sg) in images(a,b):
                        # y(a,b) = z^c * (y(a2,b2) or conj)  ->  y(a2,b2) = T_sg( z^{-c} y(a,b) )
                        # y(a,b) = z^c1 T_s1(y(r))
                        if sg==0: c2,s2=(c1-c)%15,s1
                        else: c2,s2=(-(c1-c))%15,1-s1
                        m2=pid(a2,b2)
                        if rep[m2]<0: rep[m2]=m0;rc[m2]=c2;rs[m2]=s2;stack.append((a2,b2))
                        elif (rc[m2],rs[m2])!=(c2,s2): cons[m0].append((rc[m2],rs[m2],c2,s2))
        s.rep,s.rc,s.rs=rep,rc,rs
        # ---- real parameters per rep: solve z^c1 T_s1(y) = z^c2 T_s2(y)
        def Tmat(c,sg):
            w=Z15**c;R=np.array([[w.real,-w.imag],[w.imag,w.real]])
            return R@(np.diag([1,-1]) if sg else np.eye(2))
        s.pbasis={};npar=0;s.pindex={}
        for r in reps:
            Mc=[Tmat(c1,s1)-Tmat(c2,s2) for (c1,s1,c2,s2) in set(cons.get(r,[]))]
            if Mc:
                _,sv,Vt=np.linalg.svd(np.vstack(Mc));nb=Vt[sv<1e-9]
            else: nb=np.eye(2)
            if len(nb): s.pbasis[r]=nb;s.pindex[r]=npar;npar+=len(nb)
        s.npar=npar
        log('  coords %d  monomial pairs %d  classes %d  real parameters %d  (%.0fs)'%(k,NP,len(reps),npar,time.time()-t0),flush=True)
        s.nM=nM
        # coefficient of y(m) on params: complex vector over local params
        def ycoef(m):
            r=rep[m]
            if r not in s.pbasis: return []
            nb=s.pbasis[r];c=rc[m];sg=rs[m];w=Z15**c;out=[]
            for q,bv in enumerate(nb):
                val=complex(bv[0],bv[1]);val=w*(np.conj(val) if sg else val)
                if abs(val)>1e-13: out.append((s.pindex[r]+q,val))
            return out
        s.ycoef=ycoef;s.pid=pid
        # ---- objective and normalization
        s.c=np.zeros(npar);s.n=np.zeros(npar)
        for (A,B),cnt in s.P.items():
            val=complex(np.dot(cnt,Z15**np.arange(15)))
            for (p,v) in ycoef(pid(A,B)): s.c[p]+=(val*v).real
        for A in s.M4:
            coef=math.factorial(4)
            for j in set(A): coef//=math.factorial(A.count(j))
            coef*=np.prod(s.size[list(A)].astype(float))
            for (p,v) in ycoef(pid(A,A)): s.n[p]+=(coef*v).real
        # ---- group closure (to block-diagonalise): elements (perm, chi, cj)
        G={(tuple(range(k)),tuple([0]*k),0)};fr=list(G)
        gl2=[(tuple(p),tuple(np.array(c)%15),cj) for (p,c,cj) in gens]
        while fr:
            nf=[]
            for (p1,c1,j1) in fr:
                for (p2,c2,j2) in gl2:
                    p=tuple(p2[p1[j]] for j in range(k));sg=-1 if j2 else 1
                    c=tuple((c2[p1[j]]+sg*c1[j])%15 for j in range(k));e=(p,c,j1^j2)
                    if e not in G: G.add(e);nf.append(e)
            fr=nf
            if len(G)>200000: break
        s.unitary=[(np.array(p),np.array(c)) for (p,c,j) in G if j==0]
        log('  symmetry group order %d (unitary part %d)'%(len(G),len(s.unitary)),flush=True)
        rng=np.random.default_rng(12345)
        coefT=rng.normal(size=len(s.unitary))+1j*rng.normal(size=len(s.unitary))
        # ---- moment blocks l=2,3,4 (complex Hermitian), split into components, then into eigenspaces of a
        #      random Hermitian element of the group algebra (it commutes with every symmetric moment matrix)
        s.blocks=[]
        for l in (2,3,4):
            rows=[(A,B) for A in multisets(k,l) for B in multisets(k,4-l)]
            nr=len(rows);ri={r:a for a,r in enumerate(rows)};ent={}
            adj=defaultdict(set)
            for i,(Ai,Bi) in enumerate(rows):
                for j,(Aj,Bj) in enumerate(rows):
                    m=pid(tuple(sorted(Bi+Aj)),tuple(sorted(Ai+Bj)));cf=ycoef(m)
                    if cf: ent[(i,j)]=cf;adj[i].add(j)
            # group action on rows: m_i o T = ph * m_{i'}
            act=[]
            for (p,c) in s.unitary:
                inv=np.argsort(p);img=np.zeros(nr,int);ph=np.zeros(nr,complex)
                for i,(A,B) in enumerate(rows):
                    iA=tuple(sorted(inv[list(A)]));iB=tuple(sorted(inv[list(B)]))
                    img[i]=ri[(iA,iB)];ph[i]=Z15**((int(c[list(iA)].sum())-int(c[list(iB)].sum()))%15)
                act.append((img,ph))
            seen=set();comps=[]
            for i0 in range(nr):
                if i0 in seen or i0 not in adj: continue
                comp=[];st=[i0];seen.add(i0)
                while st:
                    i=st.pop();comp.append(i)
                    for j in adj[i]:
                        if j not in seen: seen.add(j);st.append(j)
                comps.append(sorted(comp))
            # keep one component from each orbit under the unitary symmetries (equivalent blocks)
            cid={i:a for a,c in enumerate(comps) for i in c};done=set();keep=[]
            for a,c in enumerate(comps):
                if a in done: continue
                keep.append(c);done.add(a)
                for (img,ph) in act: done.add(cid.get(img[c[0]],-1))
            for comp in keep:
                loc={i:a for a,i in enumerate(comp)};nb=len(comp);cs=set(comp)
                # group algebra element restricted to the component (the action maps the component to a component;
                # use only elements that preserve it)
                H1=np.zeros((nb,nb),complex)
                for (img,ph),cT in zip(act,coefT):
                    if not all(img[i] in cs for i in comp): continue
                    R=np.zeros((nb,nb),complex)
                    for i in comp: R[loc[img[i]],loc[i]]=ph[i]
                    H1+=cT*R
                H1=H1+H1.conj().T
                I=[];Jx=[];Pp=[];Cv=[]
                params=sorted({p for i in comp for j in comp for (p,v) in ent.get((i,j),[])});pl={p:a for a,p in enumerate(params)}
                for i in comp:
                    for j in comp:
                        for (p,v) in ent.get((i,j),[]): I.append(loc[i]);Jx.append(loc[j]);Pp.append(pl[p]);Cv.append(v)
                I=np.array(I);Jx=np.array(Jx);Pp=np.array(Pp);Cv=np.array(Cv)
                isreal=np.abs(Cv.imag).max()<1e-12
                if isreal: H1=H1.real
                ev,Vv=np.linalg.eigh(H1);grp=[];a=0
                while a<nb:
                    b=a+1
                    while b<nb and abs(ev[b]-ev[a])<1e-7*max(1,abs(ev[a])): b+=1
                    grp.append(Vv[:,a:b]);a=b
                order=np.argsort(Pp,kind='stable');starts=np.searchsorted(Pp[order],np.arange(len(params)+1))
                for V in grp:
                    mdim=V.shape[1]
                    # C_p = sum coef * conj(V[i,:])^T V[j,:]
                    Cp=np.zeros((len(params),mdim,mdim),complex)
                    for q in range(len(params)):
                        e=order[starts[q]:starts[q+1]]
                        if len(e): Cp[q]=(V[I[e]].conj()*Cv[e][:,None]).T@V[Jx[e]]
                    used=np.flatnonzero(np.abs(Cp).reshape(len(params),-1).max(1)>1e-12)
                    if len(used)==0: continue
                    Cp=Cp[used]
                    if isreal:
                        assert np.abs(Cp.imag).max()<1e-10;F=np.ascontiguousarray(Cp.real)
                    else:
                        F=np.zeros((len(used),2*mdim,2*mdim))
                        F[:,:mdim,:mdim]=Cp.real;F[:,mdim:,mdim:]=Cp.real;F[:,mdim:,:mdim]=Cp.imag;F[:,:mdim,mdim:]=-Cp.imag
                    s.blocks.append(dict(l=l,rows=[rows[i] for i in comp],V=V,params=np.array(params)[used],F=F,real=bool(isreal)))
        log('  blocks %d (real %d)  sizes %s  (%.0fs)'%(len(s.blocks),sum(b['real'] for b in s.blocks),sorted([b['F'].shape[1]//(1 if b['real'] else 2) for b in s.blocks],reverse=True)[:10],time.time()-t0),flush=True)

    def vec(s,a):
        """parameter vector (least-squares symmetrised) of the moments of one state alpha"""
        h=np.array([np.prod(a[list(A)]) for A in s.M4]);Y=np.outer(h,np.conj(h)).ravel()
        return Y
    def project(s,Ysum):
        """least-squares parameters from summed moment vector over all monomial pairs"""
        num=np.zeros(s.npar);den=np.zeros(s.npar)
        # per param: x_p ~ sum_m Re(conj(coef)*y)/sum|coef|^2  (classes are disjoint, members orthogonal)
        for m in range(len(s.rep)):
            for (p,v) in s.ycoef(m): num[p]+=(np.conj(v)*Ysum[m]).real;den[p]+=abs(v)**2
        return num/np.maximum(den,1e-300)
    def P_of(s,a):
        psi=np.zeros(25,complex)
        for j,c in enumerate(s.coords):
            for (x,e) in c: psi[x]=a[j]*Z15**e
        z=psi.reshape(5,5);tot=0.0
        for u in pts:
            c=np.conj(z)*np.roll(np.roll(z,u[0],0),u[1],1);tot+=np.sum(np.abs(np.fft.fft2(c))**4)
        return tot/25/np.sum(abs(psi)**2)**4

def solve(S,x0,tol=1e-9,log=print,R2mult=1e3,tau_mult=4.,stop_lower=None,save=None):
    """min c.x  s.t. n.x=1, blocks PSD.  Newton barrier with equality constraint (KKT)."""
    c,n=S.c,S.n;x=x0/(n@x0);npar=len(c);R2=R2mult*(x@x);t0=time.time()
    def mats(x): return [np.tensordot(x[b['params']],b['F'],1) for b in S.blocks]
    def bar(x):
        q=R2-x@x
        if q<=0: return np.inf
        v=-np.log(q)
        for M in mats(x):
            C,info=sl.lapack.dpotrf(M,lower=1)
            if info: return np.inf
            v-=2*np.log(np.diag(C)).sum()
        return v
    assert np.isfinite(bar(x)),'start not interior'
    Nd=sum(b['F'].shape[1] for b in S.blocks)+1;tau=Nd/abs(c@x)
    while True:
        for itn in range(200):
            g=tau*c.copy();H=np.zeros((npar,npar))
            for b,M in zip(S.blocks,mats(x)):
                Ci=np.linalg.inv(np.linalg.cholesky(M));G=np.matmul(np.matmul(Ci[None],b['F']),Ci.T[None]).reshape(len(b['params']),-1)
                kk=M.shape[0];idx=b['params'];g[idx]-=G[:,::kk+1].sum(1);H[np.ix_(idx,idx)]+=G@G.T
            q=R2-x@x;g+=2*x/q;H+=2*np.eye(npar)/q+4*np.outer(x,x)/q**2
            K=np.block([[H,n[:,None]],[n[None,:],np.zeros((1,1))]]);sol=np.linalg.solve(K,np.concatenate([-g,[0.]]));dx=sol[:npar]
            dec=-g@dx;f0=tau*c@x+bar(x);st=1.
            while st>1e-12 and not (np.isfinite(bar(x+st*dx)) and tau*c@(x+st*dx)+bar(x+st*dx)<=f0-.1*st*dec): st*=.5
            x=x+st*dx
            if dec<1e-9 or st<=1e-12: break
        val=c@x
        log('  tau %.2e value %.12f lower %.12f dec %.1e %.0fs'%(tau,val,val-(Nd-1)/tau,dec,time.time()-t0),flush=True)
        if save: np.save(save,x)
        if (Nd-1)/tau<tol*abs(val): break
        if stop_lower is not None and val-(Nd-1)/tau>stop_lower: break
        tau*=tau_mult
    return val,x
