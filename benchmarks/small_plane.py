import sys,time,json
sys.path.insert(0,sys.argv[1])
import numpy as np, scipy.linalg as sla
from lsie.contour import circle
from lsie.elastic import ModalElasticBIE
from lsie.parallel import gamma_of, nodes_for_mode
from lsie.plane import PlaneHoleSolver, RemoteField
out={'small':[], 'plane':[]}
for k in (1,2,3,4):
    n=nodes_for_mode(k,1.0,1.0); a=[];f=[]
    for r in range(50):
        c=circle(1.0,n); t=np.zeros((c.n,3),dtype=complex); t[:,0]=np.real(c.normal); t[:,1]=np.imag(c.normal)
        s=ModalElasticBIE(c,gamma_of(k,1.0),1/3)
        t0=time.perf_counter(); s.assemble(); t1=time.perf_counter(); s.solve(t); t2=time.perf_counter()
        a.append(t1-t0); f.append(t2-t1)
    out['small'].append({'k':k,'n':n,'A':a,'F':f}); print(k,n,np.mean(a),np.mean(f),np.std(f,ddof=1),np.mean(a)/(np.mean(a)+np.mean(f)),flush=True)
for n in (128,256,384,512,768,1024,1536,2048):
    a=[];lu=[];qr=[]
    for r in range(5):
        s=PlaneHoleSolver(circle(1.0,n),RemoteField())
        t0=time.perf_counter(); s.assemble(); t1=time.perf_counter()
        M,b=s._real_system(); t2=time.perf_counter(); sla.lu_factor(M,check_finite=False); t3=time.perf_counter()
        sla.lstsq(M,b,lapack_driver='gelsy',check_finite=False); t4=time.perf_counter()
        a.append(t1-t0); lu.append(t3-t2); qr.append(t4-t3)
    out['plane'].append({'n':n,'A':a,'LU':lu,'QR':qr}); print('plane',n,np.mean(a),np.mean(lu),np.mean(qr),np.mean(a)/(np.mean(a)+np.mean(lu)),flush=True)
json.dump(out,open('small_plane.json','w'))
