"""Manufactured solution for src/mercier_check.py: one harmonic in 1/B^2, straight field lines, exact answer known."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np,mercier_check as M
# sqrt(g) B^v = psi, lambda = 0, h = (1+e cos a)/B0^2, exact k = -p'(G m + I n)/(iota m - n) h_mn cos a
nfp=4;ns=5;iota=.93;m0,n0=5,12;e=.1;G,I,psi=3.,.2,1.3
xm=np.array([0,5,10,15,20,25,30.]);xn=np.array([0,12,24,36,48,60,72.])
a=np.linspace(0,2*np.pi,4096,endpoint=False);b=1/np.sqrt(1+e*np.cos(a));bm=np.array([(b*np.cos(k*a)).mean()*(1 if k==0 else 2) for k in range(7)])
gm=np.zeros(7);gm[0]=1;one=lambda q:np.tile(q,(ns,1))
u=lambda c:one(np.array([c]+[0]*6))
w=dict(ns=ns,nfp=nfp,signgs=1,xm=np.array([0.,1.]),xn=np.array([0.,0.]),xm_nyq=xm,xn_nyq=xn,rmnc=np.tile([10.,1.],(ns,1)),zmns=np.tile([0.,1.],(ns,1)),lmns=np.zeros((ns,2)),
 bmnc=one(bm),gmnc=u(1.),bsubumnc=u(I),bsubvmnc=u(G),bsupvmnc=u(psi),iotas=np.full(ns,iota),pres=-np.arange(ns)*1e5,buco=np.full(ns,I),phips=np.full(ns,psi),DShear=np.zeros(ns),DWell=np.zeros(ns))
o=M.evaluate(w,40,surfaces=[2])
pp=M.MU0*(-1e5)*(ns-1)
U=np.arange(128)*2*np.pi/128;V=np.arange(96)*2*np.pi/96/nfp;ang=m0*U[:,None]-n0*V[None];h=1+e*np.cos(ang)
k=-pp*(G*m0+I*n0)/(iota*m0-n0)*e*np.cos(ang)/psi+pp*I/psi
R=10+np.cos(U)[:,None];ph=2*np.pi*psi;gpp=(1/ph)**2/R**2;W=4*np.pi**2/h/ph*gpp
ex=(k*W).mean()**2-W.mean()*(k*k*W).mean();print('manufactured: exact',ex,'code',o['DGeod'][0],'rel',o['DGeod'][0]/ex-1)
assert abs(o['DGeod'][0] / ex - 1) < 1e-9
