from run import root,sys,Path
import csv
import matplotlib.pyplot as plt
if len(sys.argv)>1:root=Path(sys.argv[1])
with open(root/'contributions.csv') as f:data=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(10,3.2),sharey=True,sharex=True,layout='constrained')
for ax,ref,title in zip(axes,'FH',['Global shuffle','First object preserved']):
    ax.set_title(title)
    for x in (0,100):ax.axvline(x,color='#86939c',ls='--',lw=1)
    for i,c in enumerate(['dimension','geometry','assignment']):
        for j,(route,label,marker,color) in enumerate([('average','Mean of routes','o','#155477'),('pad_first','Pad first','s','#a74b19'),('shuffle_first','Shuffle first','^','#237759')]):
            r=next(t for t in data if t['optimizer']=='pooled' and t['reference']==ref and t['route']==route and t['unit']=='percent' and t['component']==c)
            v,l,h=map(float,[r['estimate'],r['low'],r['high']])
            ax.errorbar(v,2-i+.20*(1-j),xerr=[[v-l],[h-v]],fmt=marker,ms=5,capsize=3,label=label if not i else None,color=color)
    ax.set_yticks([0,1,2],['Assignment','Geometry','Dimension'])
    ax.set_ylim(-.45,2.45)
    ax.set_xlabel('Share of mean advantage (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.savefig(root/'shares.png',dpi=230)
fig.savefig(root/'shares.pdf')
