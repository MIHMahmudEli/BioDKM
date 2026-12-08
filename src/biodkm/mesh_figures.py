"""Individual vector panels for validated MeSH lexical grounding, Figure 7."""
from pathlib import Path
from .mesh_audit import NAMES, METHODS

COLORS=('#0072B2','#D55E00','#009E73','#CC79A7','#56B4E9')
BRANCHES=('C','D','A','E','G','Other')
PANELS={'rates':'a','composition':'b','depth':'c','branches':'d'}  # final Figure 7 panel letters

def generate(root, *, output_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from .visualization import publication_style,ALGORITHM_COLORS,ALGORITHM_MARKERS
    root=Path(root);audit=root/'docs/audits/step10e_mesh'
    out=Path(output_dir) if output_dir is not None else root/'Paper/figures'
    out.mkdir(parents=True,exist_ok=True)
    allrates=pd.read_csv(audit/'MESH_AGGREGATE_COMPARISON.csv')
    rates=allrates[allrates.protocol=='corrected_exact_v1']
    depth=pd.read_csv(audit/'MESH_DEPTH_SENSITIVITY.csv')
    depth=depth[(depth.protocol=='corrected_exact_v1')&(depth.convention=='median')&(depth.method=='HDBSCAN')]
    branches=pd.read_csv(audit/'MESH_BRANCH_COMPOSITION.csv')
    branches=branches[(branches.protocol=='corrected_exact_v1')&(branches.method=='HDBSCAN')].copy()
    branches['group']=branches.branch.where(branches.branch.isin(BRANCHES),'Other')
    source=[]
    def axes(left=.29,bottom=.19,top=.82):
        fig=plt.figure(figsize=(3.55,2.54))
        return fig.add_axes([left,bottom,.96-left,top-bottom])
    def save(ax,name):
        ax.figure.savefig(out/f'fig07{PANELS[name]}_{name}.pdf',metadata={'Title':'','Author':'BioDKM','Subject':'MeSH 2024 corrected lexical grounding'})
        plt.close(ax.figure)
    def labels(ax):
        ax.set(yticks=range(5),yticklabels=NAMES,ylim=(4.55,-.55))
        ax.tick_params(axis='y',length=0)
    with publication_style(),plt.rc_context({'font.size':7.5,'axes.linewidth':.6,'ytick.labelsize':7,'xtick.labelsize':7,'legend.fontsize':7,'legend.frameon':False,'legend.handlelength':1.1,'legend.columnspacing':.8,'legend.handletextpad':.3}):
        y=np.arange(5)
        ax=axes()
        for i,method in enumerate(METHODS):
            rows=rates[rates.method==method].set_index('representation').loc[list(NAMES)]
            ax.plot(rows.rate_pct,y+(i-1)*.23,ALGORITHM_MARKERS[method],ms=4.6,color=ALGORITHM_COLORS[method],label='Ward' if method=='Hierarchical' else method)
            for rep,row in rows.iterrows():source.append(dict(panel='a',representation=rep,method=method,category='rate_pct',value=row.rate_pct))
        labels(ax);ax.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Mapped keyword occurrences (%)')
        ax.grid(axis='x',color='.90',lw=.5);ax.set_axisbelow(True)
        ax.legend(loc='lower center',bbox_to_anchor=(.45,1.04),ncol=3);save(ax,'rates')
        ax=axes()
        for i,method in enumerate(METHODS):
            rows=rates[rates.method==method].set_index('representation').loc[list(NAMES)]
            counts=[rows.strict_preferred+rows.strict_entry_term,rows.strict_curated_alias,rows.evaluated-rows.matched]
            left=np.zeros(5)
            for category,values,color,label in zip(('official','alias','not_mapped'),counts,('#357078','#E69F00','#dcdcdc'),('Official term','Alias','Not mapped')):
                widths=100*values/rows.evaluated
                ax.barh(y+(i-1)*.24,widths,left=left,height=.21,color=color,label=label if i==0 else None)
                left+=widths.to_numpy()
                for rep,value in widths.items():source.append(dict(panel='b',representation=rep,method=method,category=category,value=value))
        labels(ax);ax.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Evaluated keyword occurrences (%)')
        ax.legend(loc='lower center',bbox_to_anchor=(.40,1.04),ncol=3);save(ax,'composition')
        ax=axes(left=.18,top=.77)
        for rep,color,marker in zip(NAMES,COLORS,('o','D','^','s','v')):
            rows=depth[depth.representation==rep].sort_values('depth')
            xs=np.r_[.5,rows.depth.to_numpy(),7.5];ys=np.r_[0,rows.pct.cumsum().to_numpy(),100]
            ax.step(xs,ys,where='post',color=color,lw=1,label=rep)
            ax.plot(rows.depth,rows.pct.cumsum(),marker,ms=3,color=color,markerfacecolor='white',mew=.7)
            for x,value in zip(rows.depth,rows.pct.cumsum()):source.append(dict(panel='c',representation=rep,method='HDBSCAN',category=str(x),value=value))
        ax.set(xlim=(.5,7.5),ylim=(0,104),xticks=range(1,8),yticks=[0,25,50,75,100],xlabel='Median depth across MeSH paths',ylabel='Cumulative matched occurrences (%)')
        ax.legend(loc='lower center',bbox_to_anchor=(.47,1.04),ncol=3);save(ax,'depth')
        ax=axes(bottom=.26,top=.90)
        counts=branches.groupby(['representation','group']).allocated_occurrences.sum().unstack(fill_value=0).reindex(index=NAMES,columns=BRANCHES,fill_value=0)
        pct=counts.div(counts.sum(axis=1),axis=0)*100
        artist=ax.pcolormesh(np.arange(7),np.arange(6),pct.to_numpy(),cmap='Blues',vmin=0,vmax=100,edgecolors='white',linewidth=.6)
        for (i,j),n in np.ndenumerate(counts.to_numpy()):
            ax.text(j+.5,i+.5,f'{n:.1f}',ha='center',va='center',fontsize=7)
            source.append(dict(panel='d',representation=NAMES[i],method='HDBSCAN',category=BRANCHES[j],value=float(pct.iloc[i,j]),allocated_count=float(n)))
        ax.set(xticks=np.arange(6)+.5,xticklabels=BRANCHES,yticks=y+.5,yticklabels=NAMES,ylim=(5,0))
        ax.xaxis.tick_top();ax.tick_params(length=0)
        bar=ax.figure.add_axes([.33,.16,.58,.038]);cb=ax.figure.colorbar(artist,cax=bar,orientation='horizontal',ticks=[0,50,100])
        cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face');cb.set_label('Allocated matched occurrences (%)',labelpad=1)
        save(ax,'branches')
    pd.DataFrame(source).to_csv((out if output_dir is not None else audit)/'FIGURE_07_CORRECTED_SOURCE_DATA.csv',index=False)

