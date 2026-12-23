"""Negative controls: verify_s3.py must reject each corrupted certificate."""
import numpy as np, subprocess, sys, os, tempfile
base=dict(np.load('certificate_s3_far.npz'))
def run(mod,label,expect='rejected'):
    d=dict(base);mod(d)
    with tempfile.TemporaryDirectory() as td:
        f=os.path.join(td,'c.npz');np.savez_compressed(f,**d)
        out=subprocess.run([sys.executable,'verify_s3.py',f],capture_output=True,text=True).stdout
    last=[l for l in out.splitlines() if l.strip()][-1] if out.strip() else 'no output'
    got='accepted' if 'CERTIFICATE VALID' in last else 'rejected'
    print('%-50s -> %-8s (expected %s)%s'%(label,got,expect,'' if got==expect else '  <-- MISMATCH'))
def notpsd(d):
    Q=d['Q_2_0'].copy();e,V=np.linalg.eigh(Q);v=V[:,0];d['Q_2_0']=Q-2*abs(e[0])*np.outer(v,v)-1e-9*np.outer(v,v)*abs(Q).max()
def negZ(d): d['Z_0']=-d['Z_0']
def bigger(d): d['lam_num']=78500
def smallcap(d): d['cr']=0.99773
def movecentre(d): w=d['reps_w'].copy();w[1]=np.roll(w[1],1);d['reps_w']=w
def dropblock(d): d['Q_3_1']=np.zeros_like(d['Q_3_1'])
run(lambda d:None,'unchanged certificate','accepted')
run(notpsd,'Gram block with a negative eigenvalue')
run(negZ,'cut multiplier made negative definite')
run(bigger,'claimed level raised to 0.0785')
run(smallcap,'cap threshold below cos^2(1/21)')
run(movecentre,'one centre moved off the Clifford image')
run(dropblock,'one Gram block zeroed')
