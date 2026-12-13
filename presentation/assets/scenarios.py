import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
rng=np.random.default_rng(42)
fig,axs=plt.subplots(1,4,figsize=(11.8,2.7),sharex=True,sharey=True)
for i,(ax,r,title) in enumerate(zip(axs,[0,.6,.9,.95],['До разладки: ρ = 0','Линейная: ρ = 0,6','Линейная: ρ = 0,9','Смесь: ρ = ±0,95'])):
 u,v=rng.standard_normal((2,450)); rho=r if i<3 else r*rng.choice([-1,1],size=len(u)); y=rho*u+np.sqrt(1-rho**2)*v
 ax.scatter(u,y,s=8,alpha=.52,c='#008E9B' if i==3 else '#0010A0',edgecolors='none'); ax.set_title(title,fontsize=12,pad=7); ax.set(xlim=(-3.3,3.3),ylim=(-3.3,3.3),xlabel='X',xticks=[-3,0,3],yticks=[-3,0,3]); ax.set_aspect('equal'); ax.grid(alpha=.12); ax.tick_params(labelsize=9); [s.set_color('#DFE5EB') for s in ax.spines.values()]
axs[0].set_ylabel('Y'); fig.subplots_adjust(left=.06,right=.99,top=.86,bottom=.18,wspace=.2); fig.savefig('assets/scenarios.pdf',bbox_inches='tight',pad_inches=.05); plt.close(fig)
