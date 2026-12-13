import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams['font.sans-serif']=['Arial']; plt.rcParams['axes.unicode_minus']=False; plt.rcParams['pdf.fonttype']=42
ROOT=Path(__file__).resolve().parents[3]; SI=str(ROOT/'data'/'processed'/'si'); MM=1/25.4
SEG=['A00','A0','A','B','C','D']
COL={'A00':'#9A9A9A','A0':'#F0C979','A':'#E3A857','B':'#D98A4E','C':'#BF6336','D':'#8F3B22'}

tco=pd.read_csv(SI+'/annualized_tco_historical.csv',encoding='utf-8-sig')
T=tco.pivot_table(index='year',columns='segment',values='annualized_tco_10kcny')[SEG]
inc=pd.read_csv(SI+'/national_mean_income_2020_2025.csv',encoding='utf-8-sig').set_index('year')['pcdi_mean_cny']*2.62/1e4
B=T.div(inc,axis=0)
nat=pd.read_csv(SI+'/national_ev_sales_by_segment.csv',encoding='utf-8-sig'); nat=nat.dropna(subset=['year'])
for c in SEG: nat[c]=pd.to_numeric(nat[c],errors='coerce')
nat['year']=nat['year'].astype(int); S=nat.set_index('year')[SEG]; S=S.div(S.sum(1),axis=0)*100
yrs=list(range(2020,2026))
fig,axes=plt.subplots(1,2,figsize=(180*MM,66*MM),dpi=200); fig.subplots_adjust(left=0.075,right=0.985,top=0.95,bottom=0.13,wspace=0.26)

ax=axes[0]
for c in SEG:
    y=B[c].reindex(yrs); ax.plot(yrs,y,'-o',color=COL[c],lw=1.4,ms=3.2,mec='white',mew=0.4)
ax.set_ylabel('Affordability burden\n(annualised TCO / household income)',fontsize=7)
ax.set_xticks(yrs); ax.tick_params(labelsize=6.5,length=2)
for s in ['top','right']: ax.spines[s].set_visible(False)

ax=axes[1]
for c in SEG:
    y=S[c].reindex(yrs); ax.plot(yrs,y,'-o',color=COL[c],lw=1.4,ms=3.2,mec='white',mew=0.4)
ax.set_ylabel('Observed sales share (%)',fontsize=7)
ax.set_xticks(yrs); ax.tick_params(labelsize=6.5,length=2)
for s in ['top','right']: ax.spines[s].set_visible(False)

h=[Line2D([],[],color=COL[c],lw=1.6,marker='o',ms=3.2,label=c) for c in SEG]
axes[0].legend(handles=h,loc='upper left',ncol=2,fontsize=6,frameon=False,handlelength=1.2,columnspacing=1.0,handletextpad=0.4,borderaxespad=0.2)
fig.text(0.012,0.985,'a',fontsize=9,fontweight='bold',va='top'); fig.text(0.515,0.985,'b',fontsize=9,fontweight='bold',va='top')
OUT=Path(__file__).resolve().parent/'_out'; OUT.mkdir(parents=True,exist_ok=True)
out=str(OUT/'afford_share_consistency')
fig.savefig(out+'.png',dpi=200,bbox_inches='tight'); fig.savefig(out+'.pdf',bbox_inches='tight')
print('saved',out)
