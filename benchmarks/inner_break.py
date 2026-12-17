import sys,time,json
sys.path.insert(0,sys.argv[1]); import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from inner_bench import make, rows_part, finish
out={}
for k in (16,24):
    res=[]
    for r in range(3):
        s,t=make(k); n=s.n
        t0=time.perf_counter(); A,rs=rows_part((k,0,n)); t1=time.perf_counter()
        s.LHS=finish(s,A,rs); t2=time.perf_counter()
        s.RHS_op=s._U_operator(); t3=time.perf_counter(); s._built=True
        s.solve(t); t4=time.perf_counter()
        res.append([t1-t0,t2-t1,t3-t2,t4-t3])
    m=np.mean(res,axis=0); out[k]=dict(zip(['T_rows','finish','U_op','solve'],m.tolist())); print(k,out[k],'share T_rows',m[0]/m.sum(),flush=True)
json.dump(out,open('inner_break.json','w'),indent=1)
