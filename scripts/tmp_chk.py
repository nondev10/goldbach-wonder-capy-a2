import math, gc
import numpy as np, scipy.fft as sf
C2=0.6601618158468696
X=10**8
isp=np.ones(X+1,dtype=bool); isp[:2]=False
for i in range(2,int(X**0.5)+1):
    if isp[i]: isp[i*i::i]=False
lam=np.zeros(X+1,np.float32)
for p in np.nonzero(isp)[0]:
    q,lp=int(p),np.float32(math.log(p))
    while q<=X: lam[q]=lp; q*=int(p)
L=1
while L<2*X: L<<=1
f=np.zeros(L,np.float32); f[:X+1]=lam
del lam; gc.collect()
F=sf.rfft(f); del f; gc.collect()
P=F*np.conj(F); del F; gc.collect()
ac=sf.irfft(P,n=L); del P; gc.collect()
H=200
Sh=np.zeros(H+1); Sh[2::2]=1.0
for p in np.nonzero(isp)[0]:
    if 2<p<=H: Sh[p::p]*=(p-1)/(p-2)
xi=1/math.log(X); h=np.arange(1,H+1)
E=(ac[1:H+1].astype(np.float64)-X*2*C2*Sh[1:])/X
w=np.sin(2*np.pi*xi*h)/(np.pi*h)
cp=np.cumsum(2*E*w)
for k in (12,25,50,87,100,200):
    print("h<=%3d  2*sum E w/X = %+.5f" % (k, cp[k-1]))
print("threshold X^(8/33)=", X**(8/33))
