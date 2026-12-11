"""Compare all primary PIM-CovRet benchmarks without training."""
import argparse, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--archives',type=Path);p.add_argument('--out',type=Path)
a=p.parse_args();out=a.out or a.root/'outputs/figures/paper';out.mkdir(parents=True,exist_ok=True)
def read(kind,archive):
 path=f'outputs/reports/{kind}/benchmark/model_performance.csv'
 if a.archives:
  with zipfile.ZipFile(a.archives/archive) as z, z.open(path) as f:return pd.read_csv(f)
 return pd.read_csv(a.root/path)
c=read('models','classical_benchmark_reports.zip');r=read('deep_learning','part9_6_final_reports.zip');c=c[c.partition.eq('evaluation')].copy();r=r[r.partition.eq('evaluation') & r.sequence_length.eq(60)].copy()
assert len(c)==24 and len(r)==36 and c.rows.eq(21938).all() and r.rows.eq(21938).all()
assert not c.duplicated(['experiment','algorithm','task']).any() and not r.duplicated(['experiment','algorithm','task','seed']).any()
assert r.groupby(['experiment','algorithm','task']).seed.apply(lambda x:set(x)=={42,123,2026}).all()
records=[]
for d,recurrent in [(c,False),(r,True)]:
 for (e,alg,task),g in d.groupby(['experiment','algorithm','task']):
  metric='f1' if task=='binary' else ('macro_f1' if recurrent else 'f1_macro')
  records.append(dict(experiment=e,algorithm=alg,task=task,runs=len(g),accuracy=100*g.accuracy.mean(),accuracy_sd=100*g.accuracy.std(),f1=100*g[metric].mean(),f1_sd=100*g[metric].std(),proposed=e=='E6' and alg=='xgboost'))
s=pd.DataFrame(records);s['order']=s.experiment.str[1:].astype(int);s=s.sort_values(['order','algorithm','task']);s.to_csv(out/'all_models_comparison.csv',index=False)
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
for task in ['binary','multiclass']:
 g=s[s.task.eq(task)].reset_index(drop=True);labels=[f'{e} – '+{'random_forest':'RF','xgboost':'XGBoost','lstm':'LSTM','gru':'GRU'}[alg]+(' (proposed)' if prop else '') for e,alg,prop in zip(g.experiment,g.algorithm,g.proposed)]
 fig,ax=plt.subplots(figsize=(7.3,6.6));y=np.arange(len(g));colors=['#176b68' if prop else '#a7b3c2' for prop in g.proposed];ax.barh(y,g.f1,color=colors,height=.65);rr=g.runs.gt(1);ax.errorbar(g.loc[rr,'f1'],y[rr],xerr=g.loc[rr,'f1_sd'],fmt='none',ecolor='#303030',capsize=3,lw=.9)
 for i,v in enumerate(g.f1):ax.text(v+(g.f1_sd.iloc[i] if rr.iloc[i] else 0)+.7,i,f'{v:.2f}',va='center',fontsize=8,fontweight='bold' if g.proposed.iloc[i] else 'normal')
 ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,108);ax.set_xticks(np.arange(0,101,20));ax.set_xlabel('Binary F1 score (%)' if task=='binary' else 'Multiclass macro F1 score (%)');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);fig.tight_layout()
 for ext in ['png','svg','pdf']:fig.savefig(out/f'all_models_{task}.{ext}',dpi=600,bbox_inches='tight')
 plt.close(fig)
print(s.to_string(index=False));print(out)
