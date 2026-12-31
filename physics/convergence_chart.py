"""convergence.png: best score so far for every run, with the refined end point where a second optimiser was run"""
import json,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#666666'})
C=['#257de0','#f47230','#00b894','#f2a600']
RUNS=(('from scratch, run 1','fresh1'),('from scratch, run 2','fresh2'),('from scratch, run 3','fresh3'),('started from the hand-tuned design','warm1'))
def load(pre):
    o=[]
    for n,q in RUNS:
        f=f'search_runs/{pre}_{q}.json'
        if not os.path.exists(f): continue
        d=json.load(open(f)); r=f'search_runs/{pre}_{q}_ref.json'; end=json.load(open(r))['J'] if os.path.exists(r) else d['J']
        o.append((n,np.array(d['h']),min(end,d['J'])))
    return o
f,ax=plt.subplots(1,2,figsize=(13,6.8)); f.subplots_adjust(left=.065,right=.93,top=.79,bottom=.20,wspace=.24)
f.text(.03,.945,'Most searches from scratch end close to the chosen design',fontsize=17,weight='bold')
f.text(.03,.893,'Best score so far in each run; lower is better. The score is a fuel-burn index plus a penalty for each failed check.',color='#666666')
f.text(.03,.858,'Dots show the score after a second, different search method.',color='#666666')
for a,(pre,t) in zip(ax,(('hpt','High-pressure turbine'),('eng','Whole engine'))):
    ends=[]
    for (n,h,j),c in zip(load(pre),C):
        a.plot(np.arange(1,len(h)+1),h,color=c,lw=2,label=n,solid_capstyle='round'); a.plot([470],[j],'o',ms=8,color=c,mec='white',mew=1.5,clip_on=False,zorder=5); ends.append((j,c))
    ends.sort(); y0=-9
    for j,c in ends:
        y=max(j,y0+.36); y0=y; a.plot([474,490],[j,y],color=c,lw=1,clip_on=False); a.text(494,y,f'{j:.2f}',fontsize=10.5,va='center')
    a.set_ylim(11,20); a.set_xlim(0,470); a.set_title(t,loc='left',fontsize=13,weight='bold'); a.set_xlabel('search generation'); a.grid(axis='y',color='#e6e6e6',lw=.8); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in('top','right')]
ax[0].set_ylabel('best score (index)'); hd,lb=ax[0].get_legend_handles_labels(); f.legend(hd,lb,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.03),fontsize=11)
f.savefig('convergence.png',dpi=130,facecolor='white'); print([(pre,[(n,round(j,3)) for n,h,j in load(pre)]) for pre in('hpt','eng')])
