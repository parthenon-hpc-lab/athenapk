# replica of SubcyclingFixedIntSrcTerm; counts RK attempts for OptimalStep exponent p
import math,numpy as np
L=[l.split() for l in open('../inputs/cooling_tables/schure.cooling_1.0Z') if len(l.split())==2 and l[0]!='#']
lt=[float(a[0]) for a in L]; ll=[float(a[1])+22 for a in L]; s=lt[0];fin=lt[-1];d=lt[1]-lt[0];n=len(lt)
class V: ok=True
def f(e,C):
    if e<0 or math.isnan(e): V.ok=False; return 0.
    if e==0: return 0.
    x=math.log10(e)
    if x<s: return 0.
    if x>fin: y=.5*(x-fin)+ll[-1]
    else:
        i=min(int((x-s)/d),n-2); y=ll[i]+(x-s-d*i)*(ll[i+1]-ll[i])/d
    return -C*10**y
def rk12(h,y,g):
    k=g(y); l=y+h*k; return y+h/2*(k+g(l)),l
def rk45(h,y,g):
    k1=h*g(y);k2=h*g(y+k1/4);k3=h*g(y+3/32*k1+9/32*k2);k4=h*g(y+1932/2197*k1-7200/2197*k2+7296/2197*k3)
    k5=h*g(y+439/216*k1-8*k2+3680/513*k3-845/4104*k4);k6=h*g(y-8/27*k1+2*k2-3544/2565*k3+1859/4104*k4-11/40*k5)
    return y+16/135*k1+6656/12825*k3+28561/56430*k4-9/50*k5+2/55*k6, y+25/216*k1+1408/2565*k3+2197/4104*k4-k5/5
def solve(e,C,step,p,tol=1e-8,mx=100,dt=1.):
    g=lambda y:f(y,C); t=0;h=dt;mn=dt/mx;att=acc=0;fl=10**s;atmin=0
    while t*(1+1e-12)<dt and g(e)!=0:
        err=0
        while True:
            V.ok=True; hi,lo=step(h,e,g); att+=1
            if not V.ok:
                if h==mn: h=dt-t;hi=fl;break
                h=mn; continue
            err=abs((hi-lo)/hi)
            if err>=tol and h>mn:
                h=max(.95*h*(tol/err)**p,mn); continue
            break
        t+=h;e=hi;acc+=1; atmin+= err>=tol
        h= dt-t if err==0 else .95*h*(tol/err)**p
        h=min(max(h,mn),dt-t)
        if acc>mx+1: print('exceed'); break
    return max(e,fl),att,acc,atmin
print('stepper  dt/tcool | current: attempts accepted steps_above_tol relerr(dT) | fixed exponent: same')
for nm,st,p0,p1 in (('rk12',rk12,2,.5),('rk45',rk45,5,.2)):
  for tol in (1e-8,1e-5):
    for fr in (1e-4,1e-3,1e-2,.1,.5):
        r=[]
        tot=np.zeros((2,4))
        rng=np.random.default_rng(0)
        for _ in range(60):
            e=10**rng.uniform(5,8);C=fr*e/-f(e,1.)
            ref=solve(e,C,rk45,.2,tol=1e-13,mx=2000)[0]
            for q,p in enumerate((p0,p1)):
                a=solve(e,C,st,p,tol); tot[q]+= [a[1],a[2],a[3],0]; tot[q,3]=max(tot[q,3],abs(a[0]-ref)/abs(e-ref))
        tot[:,:3]/=60
        print(nm,tol,fr,'|',*['%.3g'%x for x in tot[0]],'|',*['%.3g'%x for x in tot[1]])
