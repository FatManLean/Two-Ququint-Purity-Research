from sdp import *
p,t=5,6;L=Level(p,t);D=np.load('lev_5_6.npz');E,n,pr=D['E'],D['n'],D['pr'];r=round(np.trace(E))
h,B=basis(E,r,n,L);print('r',r,'n.h',n@h,'P(haar)',pr@h,'E h-h',abs(E@h-h).max(),flush=True)
np.savez('basis_5_6.npz',h=h,B=B)
ks={'0':(0,0,0,0,0),'r1a':(0,0,1,0,0),'r1b':(0,0,2,0,0),'r2a':(0,0,1,1,0),'r2b':(0,0,1,2,0)}
bl=[];nm=[];t0=time.time()
for kn,k in ks.items():
    G,C=trans(L,(0,0));b=block(L,3,k,G,C);bl.append(b);nm.append((kn,'triv',b[0][1].shape[0]))
print(nm,time.time()-t0,flush=True)
v,g,y=solve(pr,h,B,bl);print('(3,3) trivial char: value',v,'gap',g,time.time()-t0,flush=True)
for kn,k in ks.items():
    b=block(L,6,k)
    if b: bl.append(b);nm.append((kn,'6,0',b[0][1].shape[0]))
v,g,y=solve(pr,h,B,bl);print('+(6,0): value',v,'gap',g,time.time()-t0,flush=True);np.save('y_5_6a.npy',y)
