"""Render the README from saved calculations. No network, external fonts or live data."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'research/results'
OUT = ROOT/'docs/figures'
OUT.mkdir(exist_ok=True)
INK, BLUE, TEAL, GOLD, RED = '#0c2239','#365aca','#00877c','#edaa45','#c84c38'
PAPER, GRID = '#f7f9fa','#dce5e9'
MODELS = {'Heston':BLUE,'SABR':TEAL,'Rough':RED}
LABELS = {'Heston':'Heston','SABR':'SABR','Rough':'Rough Heston'}
CM = LinearSegmentedColormap.from_list('sea',[INK,BLUE,'#19a6a0','#afdebd','#ffd481'])
DIV = LinearSegmentedColormap.from_list('signed',[BLUE,'#fcfcf7',RED])
plt.rcParams.update({'figure.facecolor':PAPER,'axes.facecolor':PAPER,
    'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':12,
    'axes.labelpad':7,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,
    'ytick.color':INK,'axes.edgecolor':GRID,'grid.color':GRID,'axes.axisbelow':True,
    'legend.frameon':False,'lines.linewidth':2,'xtick.major.size':0,'ytick.major.size':0})
df = pd.read_csv(DATA/'surface.csv')
bench = json.loads((DATA/'benchmark.json').read_text())
m = df.Moneyness.unique()
t = df['To expiry'].unique()
days = np.rint(t*365).astype(int)
vol = {k:df[k].to_numpy().reshape(len(t),len(m))*100 for k in ['IV',*MODELS]}


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=190,facecolor=fig.get_facecolor())
    plt.close(fig)


def sheet(n,title,subtitle,rows=1,cols=1,height=4.7,**opts):
    fig,axes = plt.subplots(rows,cols,figsize=(13,height),squeeze=False,**opts)
    fig.subplots_adjust(left=.075,right=.97,top=1-1.25/height,bottom=.67/height,wspace=.31,hspace=.52)
    fig.text(.043,1-.38/height,n,color=TEAL,weight='bold',size=14,fontfamily='monospace')
    fig.text(.088,1-.38/height,title,weight='bold',size=16)
    fig.text(.088,1-.68/height,subtitle,color='#496279',size=10.5)
    return fig,axes.ravel()


def hero():
    fig = plt.figure(figsize=(13,4.7),facecolor=INK)
    ax = fig.add_axes([.36,.04,.64,.93],facecolor=INK)
    ax.axis('off')
    x = np.linspace(0,1,161)
    ys = np.linspace(0,1,64)
    # Orthographic wireframe. The interpolation is for display only.
    z = RectBivariateSpline(t,m,vol['IV'])(t.min()+(t.max()-t.min())*ys,
                                            m.min()+np.ptp(m)*x)
    z = (z-z.min())/np.ptp(z)
    ran = np.linspace(.12,.94,len(ys))
    for j in range(len(ys)-1,-1,-1):
        y = ys[j]
        xx = x+.42*y
        yy = .43*y+.66*z[j]-.14*x
        ax.fill_between(xx,yy,-.2,color=INK,lw=0)
        color = plt.cm.viridis(ran[j])
        ax.plot(xx,yy,color=color,lw=.9)
        if j%9==0:
            ax.plot(xx,yy,color='#d4fff1',lw=.88,alpha=.65)
        if j<len(ys)-1:
            for i in range(0,len(x),8):
                ax.plot([xx[i],x[i]+.42*ys[j+1]],[yy[i],.43*ys[j+1]+.66*z[j+1,i]-.14*x[i]],
                        color='#8ee3dd',alpha=.44,lw=.64)
    ax.set(xlim=(-.03,1.45),ylim=(-.18,.97))
    fig.text(.054,.819,'QUANTITATIVE  FINANCE    /    RESEARCH',color='#8fe3d7',
             family='monospace',weight='bold',size=11)
    fig.text(.048,.52,'skewfold',size=79,color='white',weight='bold')
    fig.text(.054,.38,'Pricing and calibrating\nstochastic volatility',size=20,
             color='#e3edf6',va='top',linespacing=1.2)
    fig.text(.054,.08,'HESTON    /    SABR    /    ROUGH HESTON',color='#8fe3d7',family='monospace',size=11)
    fig.text(.96,.08,'SYNTHETIC IV    ·    30–730 DAYS',ha='right',color='#c9dbe6',family='monospace',size=10)
    save(fig,'hero')


def surfaces():
    fig,axes = sheet('01','One market, three fits','Synthetic Black IV (%)  /  Equal color scales across panels  /  White dots mark held-out strikes',cols=4,height=4.65)
    fig.subplots_adjust(right=.91,wspace=.12)
    for i,(ax,name) in enumerate(zip(axes,vol)):
        im = ax.pcolormesh(m*100,days,vol[name],cmap=CM,vmin=16,vmax=27,shading='nearest')
        ax.contour(m*100,days,vol[name],levels=np.arange(17,27),colors='white',linewidths=.7,alpha=.6)
        test = df[~df.fit]
        ax.scatter(test.Moneyness*100,test['To expiry']*365,s=5,color='white')
        ax.set(title=LABELS.get(name,'Synthetic market'),xlabel='K / F  (%)',xticks=[88,100,112],yticks=days[[0,2,3,4,5,6,7]])
        if i==0:
            ax.set_ylabel('Expiry  (days)')
        else:
            ax.set_yticklabels([])
    fig.colorbar(im,cax=fig.add_axes([.93,.15,.012,.58]),ticks=[16,18,20,22,24,26])
    save(fig,'surfaces')


def smiles():
    fig,axes = sheet('02','Smile by expiry','Synthetic market   •   Training quotes are filled, held-out quotes are hollow',cols=3,height=4.9)
    for ax,i in zip(axes,[0,3,7]):
        for key,color in MODELS.items():
            ax.plot(m*100,vol[key][i],color=color,label=LABELS[key],ls='--' if key=='Rough' else '-')
        mask = df.fit.to_numpy().reshape(len(t),-1)[i]
        ax.scatter(m*100,vol['IV'][i],s=25,facecolors=np.where(mask,INK,PAPER),edgecolor=INK,zorder=6)
        ax.set(title=f'{days[i]} days',xlabel='K / F  (%)')
        ax.grid(axis='y')
    axes[0].set_ylabel('Implied volatility  (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.96),ncol=3)
    save(fig,'smiles')


def residuals():
    fig,axes = sheet('03','Where the models miss','Model minus synthetic IV in volatility basis points   /   Both training and held-out quotes',cols=3,height=4.9)
    fig.subplots_adjust(right=.91,wspace=.16)
    lim = max(abs(vol[k]-vol['IV']).max()*100 for k in MODELS)
    for i,(ax,k) in enumerate(zip(axes,MODELS)):
        im = ax.imshow((vol[k]-vol['IV'])*100,cmap=DIV,vmin=-lim,vmax=lim,
                       origin='lower',aspect='auto',interpolation='nearest')
        ax.set(title=LABELS[k],xlabel='K / F  (%)')
        ax.set_xticks(np.arange(1,15,3),np.round(m[1::3]*100).astype(int))
        ax.set_yticks(range(8),days if i==0 else [])
        for j in [2,5,8,11]:
            ax.plot(j,7.74,marker='v',ms=4,color=INK,clip_on=False)
    axes[0].set_ylabel('Expiry  (days)')
    fig.colorbar(im,cax=fig.add_axes([.93,.14,.012,.59]))
    save(fig,'residuals')


def sensitivity():
    fig,(ax,bx) = sheet('04','The classical limit','Five variance parameters fixed   /   Six-month options   /   Adams with 2,400 steps',cols=2,height=5.)
    x = np.linspace(80,120,41)
    rows = bench['sensitivity']
    for j in [0,1,2,3,7]:
        d = rows[j]
        ax.plot(x,np.array(d['iv'])*100,color=CM(j/8),label=f"{d['H']:.2f}")
    ax.set(title='Hurst sensitivity',xlabel='Strike  (spot = 100)',ylabel='Black IV  (%)')
    ax.legend(title='H',ncol=2)
    for key,style,color,label in [('max_price_gap','o-',TEAL,'Gap to Heston'),
                                   ('time_step_change','s--',BLUE,'1,200 → 2,400 steps')]:
        bx.semilogy([r['H'] for r in rows],[r[key] for r in rows],style,color=color,label=label,ms=5)
    bx.set(title='Distance to closed-form Heston',xlabel='Hurst parameter',ylabel='Max absolute price difference')
    bx.legend(loc='center left')
    for a in (ax,bx):
        a.grid(axis='y')
    save(fig,'hurst')


def numerical():
    fig,(ax,bx) = sheet('05','Resolution, error and cost','Adams reference at 6,400 steps   /   Price errors in spot currency   /   Seven warm timings per point',cols=2,height=5.)
    for mode,label,col in [('price','41 prices',TEAL),('cf','64 CF values',BLUE)]:
        group = [v for k,v in bench[mode].items() if k.startswith('Adams')]
        ax.loglog([400,800,1600,3200],[v['max_abs'] for v in group],'o-',label=label,color=col)
    ax.set_xticks([400,800,1600,3200],[400,800,1600,3200])
    ax.minorticks_off()
    ax.set(title='Time discretization',xlabel='Adams steps',ylabel='Max absolute error')
    ax.legend()
    for series,color,mark in [('Padé',RED,'D'),('Adams',TEAL,'o')]:
        for k,v in bench['price'].items():
            if not k.startswith(series):
                continue
            x,y = v['median_ms'],v['max_abs']
            bx.loglog(x,y,mark,color=color,ms=6)
            bx.annotate(k,(x,y),xytext=(7,-6 if k=='Padé 5' else 0) if x<100 else (-3,-13),ha='left' if x<100 else 'right',
                        textcoords='offset points',size=9)
    bx.set(title='One batch of 41 strikes',xlabel='Median runtime  (ms)',ylabel='Max absolute price error')
    bx.margins(x=.13,y=.13)
    for a in [ax,bx]:
        a.grid(axis='y')
    save(fig,'numerics')


def recovery():
    rows = json.loads((DATA/'recovery.json').read_text())
    assert len(rows)==36
    fig,axes = sheet('06','Can the calibration recover H?','Top  /  Profiled loss for seed 17, with five parameters reoptimized at each H.     Bottom  /  All three free-H estimates.',
                     rows=2,cols=4,height=7.6)
    for i,h in enumerate([.05,.1,.2,.4]):
        ax,bx = axes[i],axes[i+4]
        for noise,color in [(0,TEAL),(2,BLUE),(10,RED)]:
            subset = [r for r in rows if r['H']==h and r['noise_bp']==noise]
            series = subset[0]['profile']
            ax.semilogy([v['params'][0] for v in series],[v['loss_bp2'] for v in series],
                         'o-',color=color,ms=3,label=f'{noise} bp')
            bx.scatter(np.arange(3)*.13-.13+[0,2,10].index(noise),
                       [v['free']['params'][0] for v in subset],s=24,color=color)
        ax.axvline(h,ls=':',color=INK,lw=1.4)
        bx.axhline(h,ls=':',color=INK,lw=1.4)
        ax.set(title=f'True H = {h:.2f}',xlabel='Fixed H')
        bx.set_xticks(range(3),[0,2,10])
        bx.set_xlabel('IV noise  (bp)')
        bx.set_xlim(-.45,2.45)
        for a in [ax,bx]:
            a.grid(axis='y')
    axes[0].set_ylabel('Profile MSE  (bp² proxy)')
    axes[4].set_ylabel('Fitted H')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.986),ncol=3)
    save(fig,'recovery')


if __name__=='__main__':
    hero()
    surfaces()
    smiles()
    residuals()
    sensitivity()
    numerical()
    recovery()
