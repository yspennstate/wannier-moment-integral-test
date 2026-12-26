"""Recompute ten vector figures and their finite checks. No input data files."""
import os
os.environ.setdefault('MPLCONFIGDIR',os.path.abspath('build/mpl'))
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.special import gammaln
from scipy.integrate import quad
from scipy.signal import fftconvolve
from pathlib import Path
out=Path('figures')
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'mathtext.fontset':'dejavuserif','axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'legend.frameon':False,'axes.labelpad':2,'lines.linewidth':1.65,'axes.axisbelow':True,'axes.edgecolor':'#647581','xtick.color':'#193449','ytick.color':'#193449','axes.labelcolor':'#193449'})
blue,red,green='#104D77','#B44926','#008474'
def plot():
    f,a=plt.subplots(figsize=(5.58,1.88))
    a.grid(axis='y',lw=.5,color='#d5e1e6')
    return a
def save(name):
    plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.045,metadata={'CreationDate':None})
    plt.close()
def weight(r,p): return (1+r*r)*np.log(np.e+r)**p
def shell(t,p):
    # log radius variable t, stable beyond the exponential range
    return 1/(1+np.exp(-2*t))/(t+np.log1p(np.exp(1-t)))**p
a=plot()
k=np.arange(1,21)
for p,c,m in zip([0,1,2],[blue,green,red],['o','s','^']):
    y=[quad(shell,(j-1)*np.log(2),j*np.log(2),args=(p,))[0] for j in k]
    a.semilogy(k,y,m+'-',color=c,ms=3,label=f'$p={p}$')
    print('annuli',p,y[0],y[-1])
a.set(xlabel='Dyadic annulus number',ylabel='Integral on annulus',xticks=[1,4,8,12,16,20])
a.legend(loc='center left',bbox_to_anchor=(1,.5))
save('shells')
a=plot()
z=np.arange(-3,4); z=(z[:,None]+1j*z).ravel()
h=abs(z[:,None]-z)
ds=np.linspace(3,7,100)
for alpha,c,lab in [(0,blue,'Ordinary'),(.25,red,'Exponential weight')]:
    sums=[((np.exp(-(h*d)**2/4+alpha*h*d)).sum(1)-1).max() for d in ds]
    a.semilogy(ds,sums,color=c,label=lab)
    print('row sums at spacing 5',alpha,sums[49:51])
a.axhline(.5,ls=':',color=green)
a.text(6.8,.67,'1/2',ha='right',color=green)
a.set(xlabel='Spacing of coherent states',ylabel='Off-diagonal row sum')
a.legend(loc='lower left')
save('gram')
def rotate(x):
    n=len(x); u=np.eye(n+1)[0]; rows=[]
    for i,s in enumerate(x):
        e=np.eye(n+1)[i+1]; c=np.sqrt(1-s*s)
        rows.append(c*e+s*u); u=c*u-s*e
    return np.vstack([*rows,u])
r=np.sqrt(np.arange(1,11))
s=.5/np.sqrt(weight(r,0))
M=rotate(s)
err=abs(M@M.T-np.eye(len(M))).max()
assert err<1.e-14
print('rotation defect',err,'remaining squared distance',M[-1,0]**2)
f,(a,b)=plt.subplots(1,2,figsize=(5.58,2.03),gridspec_kw={'width_ratios':[1,1.45],'wspace':.47})
for i,j in np.argwhere(M!=0):
    a.scatter(j,i,s=58*abs(M[i,j])**.68,c=blue if M[i,j]>0 else red,marker='s' if M[i,j]>0 else 'o')
a.set(xticks=[0,2,5,10],xticklabels=['$f$','$e_2$','$e_5$','$e_{10}$'],yticks=[0,4,9,10],yticklabels=['$w_1$','$w_5$','$w_{10}$','$u$'],ylim=(10.7,-.7),xlim=(-.65,10.65))
a.spines['bottom'].set_visible(False);a.spines['left'].set_visible(False);a.tick_params(length=0)
b.bar(np.arange(1,11),M[:-1,0]**2,color=blue)
b.bar(11,M[-1,0]**2,color=green)
b.set(xticks=[1,5,9,11],xticklabels=['1','5','9','$u$'],xlabel='Output or residual',ylabel='Squared share of $f$')
save('rotation')
a=plot()
# 4^k ideal points at radius 2^k. logarithms prevent overflow
k=np.arange(1,10001); t=k*np.log(2)
for p,c,ls in [(0,blue,':'),(1,green,'-'),(1.1,red,'--'),(2,blue,'-.')]:
    q=.25*shell(t,p)
    x=q*np.exp(-2*t)
    y=np.exp(-np.cumsum(q*(-np.log1p(-x)/np.where(x==0,1,x)+(x==0))))
    a.semilogx(k,y,ls,color=c,label=f'$p={p:g}$')
    print('residual',p,y[9],y[-1])
a.set(xlabel='Number of shells',ylabel='Squared distance',ylim=(-.02,1))
a.legend(loc='center left',bbox_to_anchor=(1,.5))
save('products')
a=plot()
# Stokes on circle, high order periodic quadrature
def area(v,R,n=8192):
    unit=np.exp(2j*np.pi*(np.arange(n)+.5)/n)
    u=R*unit
    return sum(np.mean((abs(u-x)-R)*np.real(np.conj(u-y)*1j*u)/abs(u-y)) for x,y in zip(v,np.roll(v,-1)))*2
v=np.array([0,1,1j]);rs=np.geomspace(2,80,150)
for w,c,lab in [(v,blue,'Original'),(v+1+.5j,green,'Translated'),(v[::-1],red,'Reversed')]:
    values=[area(w,r) for r in rs]
    print('area',lab,values[-1],area(w,2000))
    a.semilogx(rs,values,color=c,label=lab)
    assert abs(area(w,2000)-np.sign(values[-1]))<2e-6
a.set(xlabel='Disk radius',ylabel='Normalized integral',ylim=(-1.32,1.35))
a.set_xticks([2,5,10,20,40,80],labels=['2','5','10','20','40','80'])
a.legend(loc='center left',bbox_to_anchor=(1,.5))
save('area')
a=plot()
d=np.linspace(0,3.2,160)
for th,c,label in [(0,blue,'Axial'),(np.pi/4,green,'Diagonal')]:
    val=2*(1-np.maximum(0,1-d*np.cos(th)/2)*np.maximum(0,1-d*np.sin(th)/2))
    assert (val<=np.minimum(2,d*np.sqrt(2))+1e-12).all()
    a.plot(d,val,label=label,color=c)
a.plot(d,np.minimum(2,d*np.sqrt(2)),'--',color=red,label='Upper bound')
a.set(xlabel='Displacement divided by half-side',ylabel='Relative area')
a.legend(loc='lower right')
save('squares')
a=plot()
# Actual Z^2 reciprocal tail to finite outer cutoff
rmax=800
t=np.arange(-rmax,rmax+1,dtype=float)
rho=np.sort(np.hypot(t[:,None],t).ravel())
rho=rho[(rho>0)&(rho<=rmax)]
R=np.arange(1,501)
for p,c in [(1,red),(2,green),(3,blue)]:
    tail=np.cumsum(1/weight(rho[::-1],p))[::-1][np.searchsorted(rho,R,side='right')]
    a.loglog(R,tail,color=c,label=f'$p={p}$')
    print('finite tail',p,tail[0],tail[-1])
a.set(xlabel='Truncation radius',ylabel='Finite reciprocal sum')
a.legend(loc='center left',bbox_to_anchor=(1,.5))
save('tail')
a=plot()
n=np.arange(36)
b=np.exp(gammaln(n+1.5)-.5*(gammaln(n+1)+gammaln(n+2)))
assert abs(b[0]-np.sqrt(np.pi)/2)<1e-13 and np.all(np.diff(b)>0)
a.plot(n,b,'o-',color=blue,ms=3)
a.axhline(1,color=green,ls=':')
a.set(xlabel='Angular degree',ylabel='Shift weight',ylim=(.875,1.015))
save('shift')
a=plot()
t=np.linspace(-8,8,8193); dt=t[1]-t[0]; g=lambda x: np.sqrt(2)*np.exp(-2*np.pi*x*x)
y=.5*(g(t-1)+g(t+1))
outp=fftconvolve(y,g(t),mode='same')*dt
delta=np.sum(t*t*(outp-y))*dt
assert abs(delta-1/(4*np.pi))<1.e-12
print('added variance',delta)
a.plot(t,y,label='Input density',c=blue)
a.plot(t,outp,label='Marginal',c=red,ls='--')
a.set(xlabel='Position',ylabel='Density',xlim=(-2.6,2.6))
a.legend(loc='center left',bbox_to_anchor=(1,.5))
save('marginal')
a=plot()
ds=np.arange(31)
for N,c in zip([16,256,4096],[blue,green,red]):
    y=np.minimum(1/np.sqrt(1+N),np.exp(-ds/2))
    a.semilogy(ds,y,color=c,label=f'$N={N}$')
a.set(xlabel='Cell separation',ylabel='Block bound')
a.legend(loc='center left',bbox_to_anchor=(1,.5))
save('cells')
