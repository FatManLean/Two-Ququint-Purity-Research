import pickle, json, gzip
D=pickle.load(open('exact_v2_setup.pkl','rb'));X=pickle.load(open('exact_v2_S.pkl','rb'))
def q(x): return [str(a) for a in x.c]          # basis 1, w, w^2, w^3
out=dict(description="Exact degree-8 SOS certificate: P(z) - (49/625) N(z)^4 = (1/10) sum_g (sum_b m_b^* V_b S_b V_b^* m_b) o g on z(s,t)=w^{f(s,t)} g(t)",
 cubic=[1,0,1,1],cubic_meaning="f(s,t) = c0 s^3 + c1 s^2 t + c2 s t^2 + c3 t^3 over F_5",
 lam="49/625",field_basis="elements of Q(w), w = exp(2 pi i/5), stored as [a0,a1,a2,a3] meaning a0 + a1 w + a2 w^2 + a3 w^3",
 monomials="row (A,B) is m = prod_{a in A} g(a) * prod_{b in B} conj(g(b)), A and B multisets over {0..4} with |A|+|B| = 4",
 group="g ranges over the 10 maps g(t) -> g(t+a) and g(t) -> conj(g(a-t)), a in F_5",blocks=[])
for bi in X['keep']:
    b=D['blocks'][bi]
    out['blocks'].append(dict(rows=[[list(A),list(B)] for (A,B) in b['rows']],V=[[q(x) for x in v] for v in b['V']],S=[[q(x) for x in r] for r in X['S'][bi]]))
s=json.dumps(out,separators=(',',':'));gzip.open('certificate_twist.json.gz','wt').write(s)
print('blocks',len(out['blocks']),' json size %.0f kB, gz size'%(len(s)/1e3))
