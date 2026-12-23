from v2sdp import *
from v2fam import passes
f=(1,0,1,1);S=Fam(f,4);x=np.load('v2sol_1011_4.npz')['x']
good=[d for d in range(5) if passes(f[0],f[1],f[2],(f[3]+d)%5)]
mins=[np.array([w5**((d*tt**3+b*tt+c*tt*tt)%5) for tt in range(5)])/5 for d in good for b in range(5) for c in range(5)]
tot=0;mism=0
for (l,k,rows,cls),F in zip(S.blocks,S.F):
    M=np.tensordot(x,F,1);e=np.linalg.eigvalsh(M);rk=(e>1e-7*e[-1]).sum()
    # minimizer span in this block (complex vectors -> real embedded span)
    V=np.array([[np.prod(w[list(A)])*np.prod(np.conj(w[list(B)])) for (A,B) in rows] for w in mins]).T
    Vr=np.vstack([np.hstack([V.real,-V.imag]),np.hstack([V.imag,V.real])]);sv=np.linalg.svd(Vr,compute_uv=False);rm=(sv>1e-9*sv[0]).sum()
    tot+=1;mism+=rk!=rm
    if tot<=6 or rk!=rm: print('block l=%d sector %s size %d: rank of optimal moments %d (embedded), rank of minimizer span %d'%(l,k,len(rows),rk,rm))
print('blocks',tot,'with rank mismatch',mism)
