"""Negative controls: the checks in verify_barrier.py must reject bad inputs."""
import numpy as np
from verify_barrier import certify_pd, image_ranks, check_pairs
from sectors import sector_orbits, Sector, gens
from engine import Level
p,t=5,6;L=Level(p,t);Y=np.load('certificate_degree12.npz')['Y'].astype(np.float64)
Xs,Ys,As,Bs,WA,WB,K,orb=sector_orbits(p,t,3);S=Sector(L,3,0,Xs,Ys,As,Bs,K)
M=Y[S.idx]
print('certificate block (l=3, sector 0):', certify_pd(M)[0])
M2=M.copy();M2[0,1]=M2[1,0]=M2[0,1]+2*np.sqrt(M2[0,0]*M2[1,1]);print('one entry broken:',certify_pd(M2)[0])
M3=M.copy();v=np.linalg.eigh(M3)[1][:,0];M3=M3-2*abs(np.linalg.eigvalsh(M3)[0])*np.outer(v,v)-1e-12*np.abs(M).max()*np.outer(v,v);print('smallest eigenvalue pushed just below zero:',certify_pd(M3)[0])
A6=L.M.a[:,:t].astype(np.int64);order=np.argsort(L.M.w,kind='stable');start=np.searchsorted(L.M.w[order],np.arange(p**5+1))
k=L.repid[L.M.w[0]];L.T3[k,0,1]+=1;L.T3[k,1,0]+=1
img=np.zeros(len(A6),np.int64);image_ranks(A6,t,L.BN,gens(p)[2],img);bad=np.zeros(p**5,np.int64);check_pairs(order,start,L.M.w,L.repid,L.can,L.T3,img,bad)
print('class map with one pair relabelled: invariance failures',int(bad.sum()))
