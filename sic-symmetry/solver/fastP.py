"""Fast stabilizer purity P(psi) and its gradient, psi in C^25 indexed by F_5^2."""
import numpy as np
def chi_all(z):
    """z: 5x5 complex. returns C[a0,a1,k0,k1] = sum_x conj(z_{x+a}) z_x w^{k.x}  (|C| = |<z|W_{a,k}|z>|)."""
    C=np.empty((5,5,5,5),complex)
    for a0 in range(5):
        for a1 in range(5):
            sh=np.roll(np.roll(z,-a0,0),-a1,1)
            C[a0,a1]=np.fft.ifft2(np.conj(sh)*z)*25
    return C
def P_val_grad(r):
    z=(r[:25]+1j*r[25:]).reshape(5,5);N=np.sum(np.abs(z)**2)
    C=chi_all(z);A=np.abs(C)**2;S4=np.sum(A**2)
    # d S4 / d conj(z): S4 = sum |C|^4 ; dC/dconj(z_y): C(a,k) = sum_x conj(z_{x+a}) z_x w^{kx}
    #   -> d C(a,k)/d conj(z_y) = z_{y-a} w^{k(y-a)} ;  d conj(C)/d conj(z_y) = conj( dC'/dz ) = conj(z_{y+a}) ... handled via
    # g_y = sum_{a,k} 2|C|^2 [ conj(C) z_{y-a} w^{k(y-a)} + C * conj( conj(z_{y+a})... ) ]  -> compute by FFT
    G=np.zeros((5,5),complex)
    for a0 in range(5):
        for a1 in range(5):
            B=2*A[a0,a1]*np.conj(C[a0,a1])                       # coefficient for conj(C)*dC
            # sum_k B_k w^{k.u} with u=y-a  -> fft2 inverse scaled
            Fb=np.fft.fft2(B)                                    # sum_k B_k w^{-k.u}; need w^{+k.u}: use conj trick
            Fb=np.conj(np.fft.fft2(np.conj(B)))                  # sum_k B_k w^{+k.u}
            term1=np.roll(np.roll(z*Fb,a0,0),a1,1)               # at y: z_{y-a} * Fb(y-a)
            # second part: d conj(C)/d conj(z_y) where conj(C)=sum_x z_{x+a} conj(z_x) w^{-kx}: derivative wrt conj(z_y) -> z_{y+a} w^{-k y}
            B2=2*A[a0,a1]*C[a0,a1]
            Fb2=np.fft.fft2(B2)                                  # sum_k B2_k w^{-k.y}
            sh=np.roll(np.roll(z,-a0,0),-a1,1)                   # z_{y+a}
            term2=sh*Fb2
            G+=term1+term2
    P=S4/25/N**4
    # dP/dconj(z) = (1/25)[G/N^4 - 4 S4 z / N^5]
    g=(G/N**4-4*S4*z/N**5)/25
    gr=2*np.concatenate([g.real.ravel(),g.imag.ravel()])     # gradient wrt (Re z, Im z)
    return P,gr
if __name__=='__main__':
    rng=np.random.default_rng(0);r=rng.normal(size=50);P0,g=P_val_grad(r);eps=1e-6;num=np.zeros(50)
    for i in range(50):
        e=np.zeros(50);e[i]=eps;num[i]=(P_val_grad(r+e)[0]-P_val_grad(r-e)[0])/(2*eps)
    print('P %.10f  gradient check: max |analytic - numeric| = %.2e  (scale %.2e)'%(P0,np.max(np.abs(num-g)),np.max(np.abs(num))))
