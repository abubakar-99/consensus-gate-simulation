"""gate_simulation.py - Monte Carlo analysis of an AND/OR consensus gate over two LLM judges.
Reproduces Tables 1 and 2 of the manuscript (seed 20261220; requires numpy, scipy).
Parameters are illustrative, not estimated from LLM measurements.
Output printed lines: rule, latent correlation, phi among non-vulnerable, then [FDR, recall, F1, share flagged]."""
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(20261220)
N=2_000_000
def sim(rho,a,r,pi,N=N):
    T=rng.random(N)<pi
    z1=rng.standard_normal(N); e=rng.standard_normal(N)
    z2=rho*z1+np.sqrt(1-rho**2)*e
    ca=norm.ppf(1-a); cr=norm.ppf(1-r)
    c=np.where(T,cr,ca)
    f1=z1>c; f2=z2>c
    return T,f1,f2
def met(T,f):
    tp=(f&T).sum(); fp=(f&~T).sum(); fn=(~f&T).sum()
    fdr=fp/max(tp+fp,1); rec=tp/(tp+fn); f1=2*tp/(2*tp+fp+fn)
    return fdr,rec,f1,(tp+fp)/len(T)
a,r,pi=0.30,0.85,0.40
print("param a=%.2f r=%.2f pi=%.2f N=%d"%(a,r,pi,N))
T,f1_,f2_=sim(0.0,a,r,pi)
print("single",[round(x,3) for x in met(T,f1_)])
for rho in (0,0.25,0.5,0.75,0.9):
    T,f1_,f2_=sim(rho,a,r,pi)
    g=f1_&f2_; o=f1_|f2_
    nv=~T
    phi=np.corrcoef(f1_[nv],f2_[nv])[0,1]
    print("rho",rho,"phi_nonvuln",round(phi,3),"AND",[round(x,3) for x in met(T,g)],"OR",[round(x,3) for x in met(T,o)])
# self-consistency same model, within-model latent correlation 0.8
T,f1_,f2_=sim(0.8,a,r,pi); print("self-consistency(rho_w=.8) AND",[round(x,3) for x in met(T,f1_&f2_)])
# breakeven rho for gate FDR<0.15 across base false-alarm a
print("max latent rho at which AND-gate FDR<=0.15, by a (r=.85,pi=.4)")
for aa in (0.10,0.15,0.20,0.25,0.30):
    res=None
    for rho in np.arange(0,0.96,0.05):
        T,f1_,f2_=sim(rho,aa,r,pi,400000)
        if met(T,f1_&f2_)[0]<=0.15: res=round(float(rho),2)
    print(aa,res,"single FDR",round((1-pi)*aa/((1-pi)*aa+pi*r),3))
# MC seeds spread for one cell
fd=[]
for s in range(10):
    rng=np.random.default_rng(s); T,x,y=sim(0.5,a,r,pi,500000); fd.append(met(T,x&y)[0])
print("FDR rho=.5 across 10 seeds mean %.3f sd %.4f"%(np.mean(fd),np.std(fd)))
