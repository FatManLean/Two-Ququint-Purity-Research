import pickle, numpy as np, sys
for f in sys.argv[1:]:
    c=pickle.load(open(f,'rb'));out={}
    cx=[];ce=[];off=[0]
    for cc in c['coords']:
        for (x,e) in cc: cx.append(x);ce.append(e)
        off.append(len(cx))
    out['coord_x']=np.array(cx,np.int64);out['coord_e']=np.array(ce,np.int64);out['coord_off']=np.array(off,np.int64)
    out['group_perm']=np.array([g[0] for g in c['group']],np.int64);out['group_chi']=np.array([g[1] for g in c['group']],np.int64)
    out['group_conj']=np.array([g[2] for g in c['group']],np.int64);out['lam']=np.array(c['lam'])
    out['nblocks']=np.array(len(c['blocks']))
    for i,b in enumerate(c['blocks']):
        out['b%d_A'%i]=np.array([A for A,B in b['rows']],np.int64).reshape(len(b['rows']),-1)
        out['b%d_B'%i]=np.array([B for A,B in b['rows']],np.int64).reshape(len(b['rows']),-1)
        out['b%d_W'%i]=np.asarray(b['W'],complex);out['b%d_Q'%i]=np.asarray(b['Q'],complex)
    name=f.replace('cert_','').replace('.pkl','')
    np.savez_compressed('certificates/%s.npz'%name,**out);print('wrote certificates/%s.npz'%name)
