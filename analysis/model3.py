"""Cost model, bootstrap interval and LPT scheduling model (Tables 2-3, Figs. 2-3).
Run from the data/ directory:
    cd data && python ../analysis/model3.py
Reads phases_rep.json, small_plane.json, inner.json, inner_break.json; writes model3.json.
"""
import json, numpy as np
rng=np.random.default_rng(1)
d=json.load(open('phases_rep.json'))
n=np.array([r['n'] for r in d],float)
Am=np.array([np.mean(r['A']) for r in d]); As=np.array([np.std(r['A'],ddof=1) for r in d])
Fm=np.array([np.mean(r['F']) for r in d]); Fs=np.array([np.std(r['F'],ddof=1) for r in d])
SP=json.load(open('small_plane.json'))
for r in SP['small']:
    i=r['k']-1; Am[i]=np.mean(r['A']); As[i]=np.std(r['A'],ddof=1); Fm[i]=np.mean(r['F']); Fs[i]=np.std(r['F'],ddof=1)
REPS=[50 if r['k']<=4 else 5 for r in d]
T=Am+Fm; B=Am/T
s=n>=150
def fit(idx):
    c2=np.exp(np.mean(np.log(Am[idx]/n[idx]**2))); c3=np.exp(np.mean(np.log(Fm[idx]/n[idx]**3))); return c2,c3
c2,c3=fit(np.where(s)[0]); ns=c2/c3
I=np.where(s)[0]; boot=[]
for _ in range(4000):
    j=rng.choice(I,len(I)); a,b=fit(j); boot.append(a/b)
lo,hi=np.percentile(boot,[2.5,97.5])
expA=np.polyfit(np.log(n[s]),np.log(Am[s]),1); expF=np.polyfit(np.log(n[s]),np.log(Fm[s]),1)
# extrapolated crossover with measured exponents from n=886
ratio=Am[-1]/Fm[-1]; ns_ext=n[-1]*ratio**(1/(expF[0]-expA[0]))
loc=Am/Fm*n
M=np.vstack([n**2,n**3]).T/T[:,None]; cc=np.linalg.lstsq(M[s],np.ones(s.sum()),rcond=None)[0]
def lpt(w,P):
    L=np.zeros(P)
    for x in sorted(w,reverse=True): L[np.argmin(L)]+=x
    return L.max()
one={P:float(T.sum()/lpt(T,P)) for P in range(1,33)}
def two(sk,P):
    best=None
    for c in range(1,P+1):
        if P%c: continue
        g=P//c; tk=T*(sk+(1-sk)/c); S=T.sum()/lpt(tk,g)
        if best is None or S>best[0]: best=(float(S),g,c)
    return best
TW={}
for name,sk in (('0.02',np.full_like(T,0.02)),('0.1',np.full_like(T,0.1)),('0.3',np.full_like(T,0.3)),('0.37',np.full_like(T,0.37)),('fact',B)):
    TW[name]={P:two(sk,P) for P in (2,4,8,16,32,64,128)}
R={'c2':c2,'c3':c3,'nstar':ns,'ci':[lo,hi],'expA':expA[0],'expF':expF[0],'ns_ext':ns_ext,'loc':loc.tolist(),
   'beta_min':B.min(),'beta_max':B.max(),'beta_all':Am.sum()/T.sum(),'T_total':T.sum(),'T_max':T.max(),'ceil':T.sum()/T.max(),
   'nstar_tot':cc[0]/cc[1],'one':one,'two':TW,'cvA':float(np.max(As/Am)),'cvF':float(np.max(Fs/Fm)),
   'A_dev':float(np.max(np.abs(Am[s]/(c2*n[s]**2)-1))),'F_dev':float(np.max(np.abs(Fm[s]/(c3*n[s]**3)-1))),
   'rows':[(int(r['k']),int(r['n']),float(a),float(sa),float(f),float(sf),float(b)) for r,a,sa,f,sf,b in zip(d,Am,As,Fm,Fs,B)]}
R['plane']=[(r['n'],float(np.mean(r['A'])),float(np.mean(r['LU'])),float(np.mean(r['QR'])),float(np.mean(r['A'])/(np.mean(r['A'])+np.mean(r['LU']))),float(np.mean(r['A'])/(np.mean(r['A'])+np.mean(r['QR'])))) for r in SP['plane']]
R['inner']=json.load(open('inner.json')); R['inner_break']=json.load(open('inner_break.json'))
json.dump(R,open('model3.json','w'),indent=1,default=float)
for k in ('nstar','ci','expA','expF','ns_ext','beta_min','beta_max','beta_all','T_total','ceil','nstar_tot','cvA','cvF','A_dev','F_dev'): print(k,R[k])
print('loc',np.round(loc))
for P in (2,4,8,16): print(P,round(one[P],2))
for nm in TW: print(nm,{P:(round(v[0],1),v[1],v[2]) for P,v in TW[nm].items()})
