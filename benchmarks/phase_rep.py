import sys, time, json
sys.path.insert(0, sys.argv[1])
import numpy as np
from lsie.contour import circle
from lsie.elastic import ModalElasticBIE
from lsie.parallel import gamma_of, nodes_for_mode
R=int(sys.argv[2]); out=[]
for k in range(1,25):
    n=nodes_for_mode(k,1.0,1.0); a=[];f=[]
    for r in range(R):
        c=circle(1.0,n); t=np.zeros((c.n,3),dtype=complex); t[:,0]=np.real(c.normal); t[:,1]=np.imag(c.normal)
        s=ModalElasticBIE(c,gamma_of(k,1.0),1/3)
        t0=time.perf_counter(); s.assemble(); t1=time.perf_counter(); s.solve(t); t2=time.perf_counter()
        a.append(t1-t0); f.append(t2-t1)
    out.append({'k':k,'n':n,'A':a,'F':f}); print(k,n,np.mean(a),np.std(a,ddof=1),np.mean(f),np.std(f,ddof=1),flush=True)
    json.dump(out,open('phases_rep.json','w'))
