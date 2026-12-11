"""Portable result figures with readable state-matrix annotations."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(directory):
    directory=Path(directory);folder=directory/'figures';folder.mkdir(exist_ok=True)
    trajectory=pd.read_csv(directory/'analysis/trajectory_summary.csv')
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for ext in ['pdf','png']:fig.savefig(folder/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    if trajectory.setting.nunique()==1:
        for structure,group in trajectory.groupby('structure',sort=True):
            regimes=sorted(group.regime.unique());fig,axes=plt.subplots(len(regimes),3,figsize=(8,2.1*len(regimes)),squeeze=False,layout='constrained')
            for i,regime in enumerate(regimes):
                for j,(metric,title) in enumerate([('error_severity','Error burden'),('knowledge_post','Knowledge index'),('independent_performance_post','Independent performance')]):
                    ax=axes[i,j]
                    for arm,g in group[group.regime.eq(regime)].groupby('arm',sort=True):
                        g=g.sort_values('time');ax.plot(g.time,g[metric+'__mean'],label=arm,lw=1)
                    ax.set_title(regime+' / '+title,fontsize=8);ax.set_xlabel('Step');ax.grid(alpha=.15)
                    if j>0:ax.set_ylim(-.02,1.02)
            handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=min(4,len(labels)),frameon=False,fontsize=7)
            save(fig,'trajectories_'+structure)
        matrix=pd.read_csv(directory/'analysis/transition_matrix.csv')
        for structure,group in matrix.groupby('structure',sort=True):
            conditions=list(group.groupby(['regime','family','arm'],sort=True));cols=min(4,len(conditions));rows=int(np.ceil(len(conditions)/cols))
            fig,axes=plt.subplots(rows,cols,figsize=(2*cols,1.9*rows),squeeze=False,layout='constrained')
            for ax,((regime,family,arm),g) in zip(axes.flat,conditions):
                g=g.set_index('transition');values=np.array([[g.loc['VV','mean'],g.loc['VE','mean']],[g.loc['EV','mean'],g.loc['EE','mean']]])
                cm=plt.get_cmap('viridis').copy();cm.set_bad('#eeeeee');im=ax.imshow(values,vmin=0,vmax=1,cmap=cm)
                for a,row in enumerate([['VV','VE'],['EV','EE']]):
                    for b,tr in enumerate(row):
                        r=g.loc[tr];value=r['mean'];rgba=im.cmap(im.norm(value)) if np.isfinite(value) else (1,1,1,1)
                        lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                        text=f'{value:.3f}\n{int(r.numerator)}/{int(r.denominator)}' if np.isfinite(value) else 'NA\n0/0'
                        ax.text(b,a,text,ha='center',va='center',fontsize=7,color='black' if lum>.5 else 'white')
                ax.set_xticks([0,1],['Child V','Child E']);ax.set_yticks([0,1],['Parent V','Parent E']);ax.set_title(regime+' / '+arm,fontsize=7)
            for ax in axes.flat[len(conditions):]:ax.set_visible(False)
            save(fig,'transition_matrix_'+structure)
    effects=pd.read_csv(directory/'analysis/policy_contrasts.csv')
    if not effects.empty:
        selected=effects[effects.metric.isin(['co_development_score','mean_error_severity'])].copy()
        selected['label']=selected.structure+' / '+selected.regime+' / '+selected.contrast
        if selected.setting.nunique()==1:
            fig,axes=plt.subplots(1,2,figsize=(9,max(3,min(18,.14*selected.label.nunique()))),layout='constrained')
            for ax,metric in zip(axes,['co_development_score','mean_error_severity']):
                g=selected[selected.metric.eq(metric)];y=np.arange(len(g));x=g['mean'].to_numpy()
                ax.errorbar(x,y,xerr=[np.maximum(0,x-g.ci_low),np.maximum(0,g.ci_high-x)],fmt='o',ms=2,lw=.7)
                ax.set_yticks(y,g.label,fontsize=5);ax.axvline(0,color='#888',lw=.7);ax.set_title(metric);ax.invert_yaxis()
            save(fig,'policy_contrasts')
    print('Figures complete: '+str(folder),flush=True)
