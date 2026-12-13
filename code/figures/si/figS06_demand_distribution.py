import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
plt.rcParams['font.sans-serif']=['Arial']; plt.rcParams['axes.unicode_minus']=False; plt.rcParams['pdf.fonttype']=42
plt.rcParams['axes.linewidth']=0.75; plt.rcParams['xtick.major.width']=0.75; plt.rcParams['ytick.major.width']=0.75
ROOT=Path(__file__).resolve().parents[3]; ENC="utf-8-sig"; MM=1/25.4
DATA=ROOT/"data/processed"
CITIES=["Beijing","Shanghai","Guangzhou","Shenzhen","Nanjing","Chengdu","Chongqing"]

_gdp=pd.read_csv(DATA/"fig1/city_per_capita_gdp.csv",encoding=ENC).set_index("city")
GDPV={c:float(_gdp.loc[c,"pcgdp_cny"]) for c in CITIES}
_gc=LinearSegmentedColormap.from_list('gdp',['#9FD182','#6FBE6A','#3FA55F','#227E52','#0F6248'])
_gn=Normalize(min(GDPV.values()),max(GDPV.values())); TCOL={c:_gc(_gn(GDPV[c])) for c in CITIES}
ORDER=sorted(CITIES,key=lambda c:-GDPV[c])

bs=pd.read_csv(DATA/"si/demand_distribution_boxstats.csv",encoding=ENC)
BX={(r.city,r.caliber):r for r in bs.itertuples()}
CAL=[('demand_net_tau1_p50','Typical ($\\tau{=}1$, $p_{50}$)'),
     ('demand_net_tau1_p95','Heavy ($\\tau{=}1$, $p_{95}$)'),
     ('demand_net_tauobs_p95','Main ($\\tau_{\\mathrm{obs}}$, $p_{95}$)')]
nC=len(ORDER); grpw=nC+1.8
fig,ax=plt.subplots(figsize=(175*MM,74*MM),dpi=300); fig.subplots_adjust(left=0.075,right=0.985,top=0.9,bottom=0.09)
for gi,(col,lab) in enumerate(CAL):
    for ci,cn in enumerate(ORDER):
        r=BX[(cn,col)]
        pos=gi*grpw+ci
        bp=ax.bxp([dict(med=r.med,q1=r.q1,q3=r.q3,whislo=r.whislo,whishi=r.whishi,fliers=[])],
                  positions=[pos],widths=0.74,showfliers=False,patch_artist=True,
                  medianprops=dict(color='k',lw=0.8),whiskerprops=dict(lw=0.6),capprops=dict(lw=0.6),boxprops=dict(lw=0.4))
        for b in bp['boxes']: b.set(facecolor=TCOL[cn])
ax.set_xticks([gi*grpw+(nC-1)/2 for gi in range(len(CAL))])
ax.set_xticklabels([l for _,l in CAL],fontsize=8.5)
ax.set_ylabel('Net energy demand per vehicle (kWh)',fontsize=8)
ax.tick_params(axis='y',labelsize=7,length=2.4)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
for gi in range(1,len(CAL)): ax.axvline(gi*grpw-0.9,color='#ddd',lw=0.5,ls=':')
leg=[Patch(facecolor=TCOL[cn],label=cn) for cn in ORDER]
ax.legend(handles=leg,loc='upper left',ncol=7,fontsize=7,frameon=False,columnspacing=0.9,handletextpad=0.4,handlelength=1.1,bbox_to_anchor=(0,1.03))
OUT=Path(__file__).resolve().parent/"_out"
(OUT/"png").mkdir(parents=True,exist_ok=True); (OUT/"pdf").mkdir(parents=True,exist_ok=True)
fig.savefig(OUT/"png"/"demand-dist.png",dpi=200,bbox_inches='tight')
fig.savefig(OUT/"pdf"/"demand-dist.pdf",bbox_inches='tight')
print('saved',OUT/"png"/"demand-dist.png")
