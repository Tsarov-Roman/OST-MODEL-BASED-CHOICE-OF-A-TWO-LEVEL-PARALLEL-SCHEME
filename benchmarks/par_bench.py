import sys,time,json,os
sys.path.insert(0,sys.argv[1])
import numpy as np
from multiprocessing import Pool
from lsie.contour import circle
from lsie.elastic import ModalElasticBIE
from lsie.parallel import gamma_of, nodes_for_mode
def solve_mode(k):
    n=nodes_for_mode(k,1.0,1.0); c=circle(1.0,n)
    t=np.zeros((c.n,3),dtype=complex); t[:,0]=np.real(c.normal); t[:,1]=np.imag(c.normal)
    ModalElasticBIE(c,gamma_of(k,1.0),1/3).solve(t)
def run_group(g):
    t0=time.perf_counter()
    for k in g: solve_mode(k)
    return time.perf_counter()-t0
if __name__=='__main__':
    d=json.load(open('phases.json')); w={r['k']:r['assemble']+r['solve'] for r in d}
    L=[[],[]]; s=[0,0]
    for k in sorted(w,key=lambda k:-w[k]):
        i=int(np.argmin(s)); L[i].append(k); s[i]+=w[k]
    t0=time.perf_counter(); seq=run_group(list(range(1,25))); 
    t1=time.perf_counter()
    with Pool(2) as p: parts=p.map(run_group,L)
    t2=time.perf_counter()
    res={'seq':seq,'par2':t2-t1,'parts':parts,'pred':sum(w.values())/max(s)}
    print(res); json.dump(res,open('par.json','w'))
