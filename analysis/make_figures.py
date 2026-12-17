"""Figures 1-3 of the paper. Run from the data/ directory:
    cd data && python ../analysis/make_figures.py
"""
import numpy as np, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.7})
# ---------- Fig 1 architecture
fig,ax=plt.subplots(figsize=(13/2.54,7.6/2.54)); fig.subplots_adjust(0.005,0.005,0.995,0.995); ax.set_xlim(0,102.5); ax.set_ylim(0,52); ax.axis('off')
def box(x,y,w,h,t,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='square,pad=0',fc='white',ec='black',lw=0.9))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.5,fontweight='bold' if bold else 'normal')
def arr(x1,y1,x2,y2,cs='arc3'):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=0.8,color='black',connectionstyle=cs,mutation_scale=8))
W,H=20.6,8
xs=[0.4,26,51.6,77.4]
top=['Problem\nparameters','Expansion in\nthickness modes','Parallel\nsolver','Accuracy\ncontrol']
for x,tt in zip(xs,top): box(x,41,W,H,tt,bold=(tt=='Problem\nparameters'))
for i in range(3): arr(xs[i]+W,45,xs[i+1],45)
ax.add_patch(FancyBboxPatch((49.5,19),50,15.5,boxstyle='square,pad=0',fc='none',ec='black',lw=0.8,ls='--'))
ax.text(74.5,32.3,'result store',ha='center',fontsize=9,style='italic')
mid=['Error\nestimate','Reconstruction','Indexing\nand search','Record with\nmetadata']
for x,tt in zip(xs,mid): box(x,21,W,H,tt)
arr(87.7,41,87.7,29)
for i in [3,2,1]: arr(xs[i],25,xs[i-1]+W,25)
box(2,2,W,H,'Answer to\nthe query',True); box(27,2,31,H,'Adaptive extension\nof the database',True)
arr(11.5,21,11.5,10); ax.text(13.5,15.5,'error\nacceptable',fontsize=8.5,va='center')
arr(22,24,42,10,'arc3,rad=-0.25'); ax.text(44,12.5,'error\ntoo large',fontsize=8.5)
ax.plot([58,101.5,101.5,99],[6,6,45,45],color='black',lw=0.8); arr(101.5,45,98.3,45)
ax.text(79,7.4,'new points of the\nparameter space',fontsize=8.5,ha='center',va='bottom')
fig.savefig('../figures/fig1.png',dpi=600); fig.savefig('../figures/fig1.svg'); plt.close(fig)
# ---------- Fig 2
R2=json.load(open('model3.json')); PR=json.load(open('par_rep.json'))
rows=np.array([r[1:] for r in R2['rows']]); nn_=rows[:,0]; A_=rows[:,1]; F_=rows[:,3]; B_=rows[:,5]
pl=np.array(R2['plane']); 
fig,(a1,a2)=plt.subplots(1,2,figsize=(14/2.54,7.0/2.54))
xx=np.logspace(np.log10(25),np.log10(4000),300)
a1.semilogx(nn_,100*B_,'ko',ms=3,label='modal blocks')
a1.semilogx(xx,100/(1+xx/R2['nstar']),'k-',lw=1,label=r'model (5)')
a1.semilogx(pl[:,0],100*pl[:,4],'ks',ms=3,mfc='white',label='plane, LU')
a1.semilogx(pl[1:,0],100*pl[1:,5],'kd',ms=3,mfc='white',label='plane, QR')
a1.axhline(50,color='0.6',lw=0.6)
a1.set_ylim(0,102); a1.set_xlabel('contour nodes per block, $n$'); a1.set_ylabel(r'assembly share $\beta$, %')
a1.legend(frameon=False,fontsize=8.5,loc='upper center',bbox_to_anchor=(0.5,-0.3),ncol=2,columnspacing=1.0,handletextpad=0.4); a1.set_title('(a)',fontsize=9); a1.grid(alpha=0.25,lw=0.4)
from matplotlib.ticker import FixedLocator,ScalarFormatter,NullFormatter
a2.loglog(nn_,A_,'ko',ms=3,label='assembly')
a2.loglog(nn_,F_,'k^',ms=3,mfc='white',label='factorization')
xf=np.logspace(np.log10(30),np.log10(950),100)
a2.loglog(xf,R2['c2']*xf**2,'k-',lw=0.9,label=r'fit $c_2n^2$')
a2.loglog(xf,R2['c3']*xf**3,'k--',lw=0.9,label=r'fit $c_3n^3$')
a2.set_xlabel('contour nodes per block, $n$'); a2.set_ylabel('time, s'); a2.set_title('(b)',fontsize=9)
a2.xaxis.set_major_locator(FixedLocator([30,50,100,200,500])); a2.xaxis.set_major_formatter(ScalarFormatter()); a2.xaxis.set_minor_formatter(NullFormatter())
a2.legend(frameon=False,fontsize=8.5,loc='upper center',bbox_to_anchor=(0.5,-0.3),ncol=2,columnspacing=1.0,handletextpad=0.4); a2.grid(alpha=0.25,lw=0.4,which='both')
fig.tight_layout(); fig.savefig('../figures/fig2.png',dpi=600); fig.savefig('../figures/fig2.svg'); plt.close(fig)
# ---------- Fig 3
fig,ax=plt.subplots(figsize=(13/2.54,9.5/2.54))
P=np.array([1,2,4,8,16,32,64,128])
one=[R2['one'][str(min(p,32))] for p in P]
ax.plot(P,one,'k-',lw=1,marker='o',ms=3,label='one level (whole blocks)')
for key,ls,mk,lab in [('0.02','--','s','two levels, $s$ = 0.02'),('0.1','-.','^','two levels, $s$ = 0.1'),('0.37',(0,(5,1,1,1,1,1)),'D','two levels, $s$ = 0.37 (measured)'),('fact',':','v',r'parallel factorization only, $s_k=\beta_k$')]:
    Ps=[1,2,4,8,16,32,64,128]; S=[1.0]+[R2['two'][key][str(p)][0] for p in Ps[1:]]
    ax.plot(Ps,S,'k',ls=ls,marker=mk,ms=3.5,lw=1,mfc='white',label=lab)
ax.plot([2],[np.mean(PR['seq'])/np.mean(PR['par'])],'k*',ms=8,label='measured, whole blocks on two cores')
ax.plot(P,P,color='0.6',lw=0.6)
ax.set_xscale('log',base=2); ax.set_yscale('log',base=2)
ax.set_xticks(P); ax.set_xticklabels([str(p) for p in P]); ax.set_yticks([1,2,4,8,16,32,64,128]); ax.set_yticklabels(['1','2','4','8','16','32','64','128'])
ax.set_xlabel('number of cores, $P$'); ax.set_ylabel('speedup')
ax.legend(frameon=False,fontsize=8.5,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=2,handlelength=2.6); ax.grid(alpha=0.25,lw=0.4)
fig.tight_layout(); fig.savefig('../figures/fig3.png',dpi=600); fig.savefig('../figures/fig3.svg'); plt.close(fig)
