import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
R=str(Path(__file__).resolve().parent.parent)+'/'
NAVY,BLUE,ORANGE,RED,GRID='#051C2C','#2251FF','#E08A00','#D90012','#E3E8EE'
plt.rcParams.update({'font.family':'Liberation Sans','font.size':13,'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,
 'axes.edgecolor':'#9AA6B2','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.8})
TITLE={'family':'DejaVu Serif','size':19,'weight':'normal','color':NAVY}
TAG={'size':10.5,'weight':'bold','color':BLUE}

# Figure 1: household gap over time
m=pd.read_csv(R+'results/gap_monthly.csv'); m=m[m.pair=='hh'].copy(); m['date']=pd.to_datetime(m.month)
c=pd.read_csv(R+'results/gap_cycles.csv'); c=c[c.pair=='hh']
fig,ax=plt.subplots(figsize=(12,6.4),dpi=160)
for _,r in c.iterrows():
    ax.axvspan(pd.to_datetime(r.start),pd.to_datetime(r.end)+pd.offsets.MonthBegin(1),color='#FBEBEC' if r.kind=='tightening' else '#EAF0FF',zorder=0,lw=0)
ax.plot(m.date,m.policy,color=BLUE,lw=1.6,ls=(0,(5,4)),label='CBA policy rate')
ax.plot(m.date,m.loan,color=RED,lw=1.6,label='Household loans, over 1 year')
ax.plot(m.date,m.deposit,color=ORANGE,lw=1.6,label='Household deposits, up to 1 year')
ax.plot(m.date,m.gap,color=NAVY,lw=3,label='Gap = loan rate minus deposit rate')
ax.set_ylim(0,None); ax.set_ylabel('% per year / pp'); ax.margins(x=0)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.08),ncol=2,frameon=False,fontsize=12)
fig.text(0.06,0.965,'ARMENIA · CBA DATA · JAN 2010 TO OCT 2026',**TAG)
fig.text(0.06,0.905,'Household loan rates, deposit rates and the gap between them',**TITLE)
fig.text(0.06,0.02,'Shaded: CBA tightening (red) and easing (blue) cycles. Source: Central Bank of Armenia, new AMD business rates. Calculations: Hakob Tarposhyan.',size=10.5,color=NAVY)
fig.subplots_adjust(left=0.06,right=0.98,top=0.85,bottom=0.22)
fig.savefig(R+'figures/gap_households.png'); plt.close(fig)

# Figure 2: response after a 1 pp hike (households, without crisis)
t=pd.read_csv(R+'results/gap_tests.csv'); t=t[(t.pair=='hh')&(t['sample']=='excrisis')]
g=t[t.measure=='gap'].sort_values('h'); l=t[t.measure=='loan'].sort_values('h'); d=t[t.measure=='deposit'].sort_values('h')
fig,ax=plt.subplots(figsize=(12,6.4),dpi=160)
ax.fill_between(g.h,g.hike_lo,g.hike_hi,color=NAVY,alpha=0.10,lw=0,label='Gap, 90% band')
ax.plot(g.h,g.policy_after_hike,color=BLUE,lw=1.6,ls=(0,(5,4)),label='CBA policy rate')
ax.plot(l.h,l.hike,color=RED,lw=2.2,label='Household loan rate')
ax.plot(d.h,d.hike,color=ORANGE,lw=2.2,label='Household deposit rate')
ax.plot(g.h,g.hike,color=NAVY,lw=3,marker='o',ms=4,label='Gap')
ax.axhline(0,color='#9AA6B2',lw=1)
ax.set_xticks(range(13)); ax.set_xlim(0,12); ax.set_xlabel('Months after the hike'); ax.set_ylabel('Change, pp')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.12),ncol=5,frameon=False,fontsize=12)
fig.text(0.06,0.965,'LOCAL PROJECTIONS · 2010 TO 2026 WITHOUT THE 2014–16 CRISIS',**TAG)
fig.text(0.06,0.905,'What happens in the 12 months after a 1 pp CBA hike',**TITLE)
fig.text(0.06,0.02,'Includes the further hikes that usually follow. Same controls for loan, deposit and gap. Source: Central Bank of Armenia. Calculations: Hakob Tarposhyan.',size=10.5,color=NAVY)
fig.subplots_adjust(left=0.06,right=0.98,top=0.85,bottom=0.24)
fig.savefig(R+'figures/gap_after_hike.png'); plt.close(fig)
print('ok')
