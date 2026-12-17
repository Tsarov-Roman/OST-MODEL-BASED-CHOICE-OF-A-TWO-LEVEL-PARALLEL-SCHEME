import sys, time, json, os
sys.path.insert(0, sys.argv[1])
import numpy as np
from lsie.contour import circle
from lsie.elastic import ModalElasticBIE
from lsie.parallel import gamma_of, nodes_for_mode
H=1.0; A=1.0; NU=1/3
K=int(sys.argv[2]); rep=int(sys.argv[3])
out=[]
for k in range(1,K+1):
    n=nodes_for_mode(k,H,A)
    best=None
    for r in range(rep if n<500 else 1):
        c=circle(A,n)
        t=np.zeros((c.n,3),dtype=complex); t[:,0]=np.real(c.normal); t[:,1]=np.imag(c.normal)
        s=ModalElasticBIE(c,gamma_of(k,H),NU)
        t0=time.perf_counter(); s.assemble(); t1=time.perf_counter(); s.solve(t); t2=time.perf_counter()
        cur=(t1-t0,t2-t1)
        if best is None or sum(cur)<sum(best): best=cur
    out.append({'k':k,'n':n,'assemble':best[0],'solve':best[1]})
    print(k,n,'%.3f %.3f'%best,flush=True)
    json.dump(out,open('phases.json','w'),indent=1)
