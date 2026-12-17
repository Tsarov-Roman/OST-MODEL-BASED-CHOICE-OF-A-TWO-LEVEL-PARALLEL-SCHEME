import sys,time,json
sys.path.insert(0,sys.argv[1])
import numpy as np
from lsie.contour import circle
from lsie.plane import PlaneHoleSolver, RemoteField
out=[]
for n in (128,256,384,512,768,1024,1536,2048,3072):
    best=None
    for r in range(3 if n<1500 else 1):
        s=PlaneHoleSolver(circle(1.0,n),RemoteField())
        t0=time.perf_counter(); s.assemble(); t1=time.perf_counter(); s.solve('qr'); t2=time.perf_counter()
        cur=(t1-t0,t2-t1)
        if best is None or sum(cur)<sum(best): best=cur
    out.append({'n':n,'assemble':best[0],'solve':best[1]}); print(n,'%.4f %.4f %.3f'%(best[0],best[1],best[0]/sum(best)),flush=True)
json.dump(out,open('plane.json','w'),indent=1)
