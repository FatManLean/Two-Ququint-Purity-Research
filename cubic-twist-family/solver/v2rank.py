"""Rank of each optimal moment block vs rank of the span of the family's cubic-state minimizers.  usage: python3 v2rank.py a,b,c,d"""
import sys
from v2sdp import *
from v2fam import passes
f=tuple(int(a) for a in sys.argv[1].split(','));S=Fam(f,4);x=np.load('v2sol_%s_4.npz'%''.join(map(str,f)))['x']
good=[d for d in range(5) if passes(f[0],f[1],f[2],(f[3]+d)%5)]
mins=[np.array([w5**((d*tt**3+b*tt+c*tt*tt)%5) for tt in range(5)])/5 for d in good for b in range(5) for c in range(5)]
tot=0;mism=0
for (l,k,rows,cls),F in zip(S.blocks,S.F):
    M=np.tensordot(x,F,1);e=np.linalg.eigvalsh(M);rk=(e>1e-6*e[-1]).sum()
    V=np.array([[np.prod(w[list(A)])*np.prod(np.conj(w[list(B)])) for (A,B) in rows] for w in mins]).T
    Vr=np.vstack([np.hstack([V.real,-V.imag]),np.hstack([V.imag,V.real])]);sv=np.linalg.svd(Vr,compute_uv=False);rm=(sv>1e-9*sv[0]).sum()
    tot+=1;mism+=rk!=rm
    if rk!=rm: print('block l=%d sector %s size %d: rank of optimal moments %d, rank of minimizer span %d'%(l,k,len(rows),rk,rm))
print('cubic',f,' minimizer cubics d =',good,' blocks',tot,' rank mismatches',mism)
