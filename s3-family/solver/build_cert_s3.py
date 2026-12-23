"""Write the certificate for: P >= 49/625 on the far region of the S3-fixed subspace."""
import sys
exec(open('dual_center.py').read().split("y0=h+B@st['u']")[0])
D=np.load('dual_center.npz');y=D['y'];lam_num,lam_den=78401,1000000
Qs={};k_=0
for l in range(2,5):
    ML=multisets(S.m,l);MR=multisets(S.m,4-l);sec={}
    for A in ML:
        for Bq in MR: sec.setdefault((S.wt(A)-S.wt(Bq))%5,[]).append((A,Bq))
    for kk,rows in sec.items():
        b=R.blocks[k_];k_+=1;Q=np.linalg.inv(y[b]);Qs['Q_%d_%d'%(l,kk)]=(Q+Q.T)/2
cutd={}
for i,cb in enumerate(cuts):
    Z=np.linalg.inv(cb.mat(y));cutd['W_%d'%i]=cb.W;cutd['Z_%d'%i]=(Z+Z.conj().T)/2
# which representative / which l each cut belongs to: parts were built as [rep0 l=3, rep0 l=2, rep1 l=3, ...]; cuts kept only l=2 parts
allparts=[(g,l) for g in range(4) for l in (3,2)]
kept=[allparts[i] for i,W in enumerate(pickle.load(open('far2_best.pkl','rb'))['W']) if W.shape[1]]
# words for the representatives: BFS from z1 with generators J (Fourier, trace pairing), M (x->mu x), N (phase w^N(x)), C (conj)
J=np.array([[w5**tr(mul(a,b)) for b in pts] for a in pts])/5
pm=perm(lambda q:mul(mu,q));Mmat=np.zeros((25,25));Mmat[pm,np.arange(25)]=1
Nd=np.array([w5**mul(q,frob(q))[0] for q in pts])
gens={'J':lambda v:J@v,'M':lambda v:Mmat@v,'N':lambda v:Nd*v,'C':lambda v:np.conj(v)}
z1=np.array([w5**tr(pw(q,3)) for q in pts])/5
def same(a,b): return abs(abs(np.vdot(a,b))-1)<1e-9
seen=[(z1,'')];fr=[(z1,'')]
while fr:
    nf=[]
    for v,wd in fr:
        for gname,g in gens.items():
            u2=g(v)
            if not any(same(u2,x) for x,_ in seen): seen.append((u2,wd+gname));nf.append((u2,wd+gname))
    fr=nf
print('orbit size',len(seen))
reps=np.load('reps7.npy');Eo=np.zeros((25,S.m))
for kk,x in enumerate(S.orb): Eo[x,kk]=1/np.sqrt(len(x))
words=[];wt=[]
for v in reps:
    z=Eo@v;wd=next(wd for x,wd in seen if same(x,z));words.append(wd);wt.append(np.array([z[o[0]] for o in S.orb]))
print('representative words',words)
np.savez_compressed('certificate_s3_far.npz',lam_num=lam_num,lam_den=lam_den,cr=0.99774,orbits=np.array([sorted(o)+[-1]*(6-len(o)) for o in S.orb]),
    reps_w=np.array(wt),rep_words=np.array(words),cut_rep=np.array([g for g,l in kept]),**Qs,**cutd)
print('saved; blocks',len(Qs),'cuts',len(cuts),'kept',kept)
