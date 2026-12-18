"""Vector figures for the Access paper. Every point comes from the validated JSON."""
from pathlib import Path
from fontTools import subset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.font_manager import findfont,FontProperties
from matplotlib.ticker import NullFormatter,FixedLocator,NullLocator
import bind_v9_ieee_access as b

COLORS=['#00558C','#C44619','#00826D','#78409C','#434549']
SYMS=['o','s','^','D','v']
LS=['-','--','-.',':','--']
FW=7.16

def configure():
    face='Times New Roman'
    try: findfont(FontProperties(family=[face]),fallback_to_default=False)
    except ValueError: face='DejaVu Serif'
    plt.rcParams.update({'font.family':face,'font.size':9,'axes.labelsize':9,
          'axes.titlesize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
          'legend.fontsize':8.4,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,
          'axes.edgecolor':'#24272B','axes.linewidth':.82,'axes.axisbelow':True,
          'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
          'xtick.major.size':3,'ytick.major.size':3,'xtick.minor.visible':False,'ytick.minor.visible':False,
          'legend.frameon':False,'legend.handlelength':2.25,'legend.columnspacing':1.35,
          'legend.handletextpad':.45,'axes.labelpad':2.2,'lines.solid_capstyle':'round'})

def axes(n,ht=2.30,top=.80):
    fig,ax=plt.subplots(1,n,figsize=(FW,ht),squeeze=False)
    fig.subplots_adjust(left=.076,right=.982,top=top,bottom=.215,wspace=.34 if n==3 else .265)
    for z in ax[0]:
        z.grid(color='#D6DADF',lw=.46,ls='--',which='major')
        z.tick_params(which='both',pad=3)
    return fig,ax[0]

def plot(z,x,y,i,label):
    z.plot(x,y,color=COLORS[i],lw=1.44,ls=LS[i],marker=SYMS[i],
           ms=4.35,mew=1.06,mfc='white',mec=COLORS[i],label=label,clip_on=True)
def crossover(z,rows,key,competitors,better):
    # Highlight only the interval delimited by actual adjacent observations.
    # The curve segments do not identify a threshold within it.
    brackets=set()
    for other in competitors:
        d=[b.mse(r)-b.mse(r,other) for r in rows]
        bounds=[(a[key],c[key]) for a,c,u,v in zip(rows,rows[1:],d,d[1:]) if u*v<0]
        b.require(len(bounds)==1 and (d[-1]<0)==better,'one measured reversal')
        brackets.add(bounds[0])
    lo,hi=brackets.pop()
    b.require(not brackets and lo<hi,'shared sample bracket')
    z.axvspan(lo,hi,fc='#E2ECF4',ec='none',zorder=.03)
    return Patch(fc='#E2ECF4',ec='#9FB3C4',linewidth=.5),[lo,hi]

def reference(z,value):
    z.hlines(value,*z.get_xlim(),color='#6B7882',lw=.8,linestyles=(0,(3,2)),zorder=1.75)

def leg(z,loc='best',**kw):
    return z.legend(loc=loc,borderpad=.18,labelspacing=.26,**kw)
def save(fig,out,name):
    fig.canvas.draw()
    box=fig.get_window_extent()
    for t in fig.findobj(match=matplotlib.text.Text):
        if not t.get_text() or not t.get_visible(): continue
        bb=t.get_window_extent()
        if bb.width and bb.height and (bb.x0<-.5 or bb.y0<-.5 or bb.x1>box.x1+.5 or bb.y1>box.y1+.5):
            raise ValueError((name,t.get_text(),'outside canvas',bb))
    # A Times New Roman font on Windows may carry a language-metadata
    # table. It is not a glyph table and does not enter a subset PDF.
    # Limit the option to this export and restore fontTools immediately.
    options=subset.Options
    saved=getattr(options,'_drop_tables_default',None)
    try:
        if isinstance(saved,list): options._drop_tables_default=saved+['meta']
        fig.savefig(out/(name+'.pdf'),metadata={'Creator':'Chebyshev-Stein numerical experiments',
            'CreationDate':None,'ModDate':None,'Title':name.replace('_',' ')})
    finally:
        if isinstance(saved,list): options._drop_tables_default=saved
    for resolution in (165,600):
        preview=out.parent/'audit'/('figures_'+str(resolution))
        preview.mkdir(parents=True,exist_ok=True)
        fig.savefig(preview/(name+'.png'),dpi=resolution,facecolor='white')
    curves=[]
    for ax in fig.axes:
        curves.append([dict(label=line.get_label(),xy=line.get_xydata().tolist()) for line in ax.get_lines()])
    b.dump(out.parent/'audit'/('data_'+name+'.json'),curves)
    plt.close(fig)

def make(C,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    configure()
    fig,(z,y,w)=axes(3,2.50,.932)
    timing=[x for k in [b.P,b.T] for x in C[k].values() if x['shape'][0]==x['shape'][1]]
    for i,p in enumerate(['FP64','FP32','TF32']):
        ar=sorted([x for x in timing if x['precision']==p],key=lambda t:t['shape'])
        n=[x['shape'][0]/1024 for x in ar]
        plot(z,n,[x['speedup_auto_vs_bbp'] for x in ar],i,p)
        plot(y,n,[b.share(x) for x in ar],i,p)
    for i,ax in enumerate((z,y)):
        ax.set_xticks([3,8,12,16,20,24])
        ax.set_xlim(1.3,25.7)
        ax.set_xlabel('('+('ab'[i])+r')  Order $N/1024$')
    z.set_ylabel(r'Speedup ($\times$)')
    z.set_ylim(.58,8.15)
    z.set_yticks([1,2,3,4,5,6,7,8])
    reference(z,1)
    z.text(24.6,1.19,'Parity',ha='right',va='bottom',color='#354854',fontsize=8.3)
    y.set_ylabel('Calibration share (%)')
    y.set_yscale('log')
    y.set_ylim(.85,85)
    y.set_yticks([1,2,5,10,20,50],labels=[1,2,5,10,20,50])
    y.yaxis.set_minor_locator(NullLocator())
    leg(y,'upper right')
    pr=list(C[b.PR].values())
    ds=sorted({x['shape'][0] for x in pr})
    for i,p in enumerate(['FP32','TF32'],1):
        vals=[max(abs(t['comparison'][p]['rel_diff_auto_vs_fp64'])*100 for t in pr if t['shape'][0]==n) for n in ds]
        plot(w,[n/1024 for n in ds],vals,i,p)
    w.set_yscale('log')
    w.set_ylim(0.00035,100)
    w.set_yticks([.001,.01,.1,1,10,100])
    w.yaxis.set_minor_locator(NullLocator())
    w.set_xlim(2,17)
    w.set_xticks([3,8,12,16])
    w.xaxis.set_minor_locator(FixedLocator([4]))
    reference(w,1)
    w.text(16.6,1.20,'1%',ha='right',va='bottom',color='#354854',fontsize=8.3)
    w.set_xlabel(r'(c)  Order $N/1024$')
    w.set_ylabel('Max. rel. error change (%)')
    save(fig,out,'hardware')

    spans={}
    fig,(x1,x2)=axes(2,2.45,.805)
    for lab,z,p in [('a',x1,'near_low_rank'),('b',x2,'asymmetric')]:
        arr=sorted([x for x in C[b.SW].values() if x['prior']==p],key=lambda x:x['v'])
        z.set_xscale('log')
        z.set_yscale('log')
        for j,(m,l) in enumerate([(b.A,'CS'),(b.BT,r'BBP$^\circ$'),(b.LT,r'LW$^\circ$')]):
            vals=[b.diff(x,m) for x in arr]
            b.require(min(vals)>0,'log axis for positive excess only')
            plot(z,[x['v'] for x in arr],vals,j,l)
        z.set_xticks([.005,.01,.02,.05,.1,.2,.5,1],labels=['0.005','0.01','0.02','0.05','0.1','0.2','0.5','1'])
        z.set_xlim(.004,1.22)
        patch,spans[p]=crossover(z,arr,'v',(b.BT,b.LT),True)
        z.set_ylim(.0065,17)
        z.set_yticks([.01,.1,1,10],labels=['0.01','0.1','1','10'])
        z.yaxis.set_minor_locator(NullLocator())
        z.xaxis.set_minor_locator(NullLocator())
        z.set_ylabel('Excess over RIE (%)')
        z.set_xlabel('('+lab+')  '+b.NAMES[p]+r', noise power $v$')
    h,labels=x1.get_legend_handles_labels()
    fig.legend(h+[patch],labels+['Crossover interval'],loc='upper center',ncol=4,bbox_to_anchor=(.515,.999))
    save(fig,out,'noise_sweep')

    fig,(z,y)=axes(2,2.47,.936)
    for i,x in enumerate(C['V1-collapse'].values()):
        n=x['shape'][0]
        q=x['q_grid']
        label=('Three bands' if x['prior']=='asymmetric' else 'Near low rank')+', '+str(n)
        plot(z,q,[100*x['scaling'][str(k)]['abs_rel_div_err']['mean'] for k in q],i,label)
    z.set_xscale('log',base=2)
    z.set_xticks(q,labels=q)
    z.set_xlim(.90*min(q),1.14*max(q))
    z.set_yticks([.1,.2,.3,.4,.5,.6])
    z.set_ylim(.016,.685)
    z.set_xlabel(r'(a)  Probe count $Q$')
    z.set_ylabel('Divergence error (%)')
    leg(z,'upper right')
    for i,x in enumerate(C['V1-frontier'].values()):
        p=x['prior']
        ms=['p1','p2','p4','p8','p12','C16']
        plot(y,range(len(ms)),[b.diff(x,m) for m in ms],i,b.NAMES[p])
    y.set_xticks(range(len(ms)),labels=['P1','P2','P4','P8','P12','C16'])
    y.set_xlim(-.27,5.32)
    y.set_yscale('log')
    y.set_ylim(.038,100)
    reference(y,1)
    y.set_yticks([.1,1,10,100],labels=['0.1','1','10','100'])
    y.yaxis.set_minor_locator(NullLocator())
    y.set_xlabel('(b)  Fixed polynomial family')
    y.set_ylabel('Excess over RIE (%)')
    leg(y,'upper right',ncol=1)
    save(fig,out,'calibration')

    fig,(z,y)=axes(2,2.47,.937)
    vm=sorted(C['V2-vmismatch'].values(),key=lambda x:x['delta_v'])
    for i,(m,label) in enumerate([(b.A,'CS'),(b.BB,'BBP')]):
        plot(z,[x['delta_v']*100 for x in vm],[b.diff(x,m) for x in vm],i,label)
    z.set_xticks([-20,-10,0,10,20])
    z.set_yticks([.5,1,1.5,2])
    z.set_ylim(.08,2.17)
    z.set_xlabel('(a)  Noise-power mismatch (%)')
    z.set_ylabel('Excess over RIE (%)')
    leg(z,'upper center',ncol=2,columnspacing=1.)
    rr=sorted(C['V2-effrank'].values(),key=lambda x:x['alpha'])
    for i,(m,label) in enumerate([(b.A,'CS'),(b.BB,'BBP'),('GD-EVD','GD'),('RSVD64','Rank 64')]):
        plot(y,[x['alpha'] for x in rr],[b.mse(x,m) for x in rr],i,label)
    y.set_xlabel(r'(b)  Power exponent $\alpha$')
    y.set_ylabel('Mean squared error')
    y.set_yscale('log')
    y.set_ylim(.0032,1.6)
    y.set_yticks([.005,.01,.05,.1,.5,1],labels=['0.005','0.01','0.05','0.1','0.5','1'])
    y.yaxis.set_minor_locator(NullLocator())
    y.set_xticks([x['alpha'] for x in rr])
    patch,spans['power_law']=crossover(y,rr,'alpha',('GD-EVD',),False)
    h,labels=y.get_legend_handles_labels()
    leg(y,'upper right',handles=h+[patch],labels=labels+['CS–GD crossover'])
    save(fig,out,'boundaries')
    b.dump(out.parent/'audit'/'crossovers.json',spans)
    return sorted(p.name for p in out.glob('*.pdf'))

if __name__=='__main__':
    make(b.rawfiles()[0],b.FINAL/'figures')
