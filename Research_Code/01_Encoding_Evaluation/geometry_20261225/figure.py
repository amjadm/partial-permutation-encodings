from run import np, root, sys, Path
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
if len(sys.argv)>1:root=Path(sys.argv[1]).resolve()
fig,axs=plt.subplots(1,3,figsize=(10,3.45),width_ratios=[1,1,1.65],layout='constrained')
x=np.linspace(0,1,801)
for i,ax in enumerate(axs[:2]):
    u=np.linspace(.0005,.9995,1000)
    z=2*(u[None,:]>=.5)+(((u[:,None]+.25*i*np.sin(4*np.pi*u))%1)>=.5)
    from matplotlib.colors import ListedColormap
    ax.imshow(z,origin='lower',extent=(0,1,0,1),cmap=ListedColormap(['#c7e1ed','#5794b7','#f6dda6','#d88346']))
    ax.scatter([.25,.25,.75,.75],[.25,.75,.25,.75],s=22,c='#122338')
    ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.set_xlabel('First input')
    ax.set_title(['Rectangular grid','Sheared grid'][i])
axs[0].set_ylabel('Second input')
ax=axs[2]
with open(root/'contrasts.csv') as f: rows=list(csv.DictReader(f))
ax.axvline(0,color='#68717b',lw=1,ls='--')
for i,opt in enumerate(['cma','de','pso']):
    for j,(k,c,label) in enumerate([('dimension','#175782','Extra inputs'),('layout','#ac4c0c','Shear')]):
        r=next(t for t in rows if t['optimizer']==opt and t['contrast']=='B_'+k)
        m,l,h=map(float,[r['estimate'],r['low'],r['high']])
        ax.errorbar(m,2-i+.12-.24*j,xerr=[[m-l],[h-m]],fmt=['o','s'][j],color=c,capsize=3,label=label if not i else None)
ax.set_yticks([2,1,0],['CMA-ES','DE','PSO'])
ax.set_ylim(-.4,2.45)
ax.set_xticks([-.01,0,.01])
ax.set_xlabel('Mean change in cost')
ax.set_title('Paired estimates')
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.42),frameon=False,ncol=2,fontsize=9)
for ext in ['png','pdf']:fig.savefig(root/('geometry.'+ext),dpi=225,bbox_inches='tight')
