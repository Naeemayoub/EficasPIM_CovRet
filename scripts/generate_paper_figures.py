"""Read-only PIM-CovRet publication plots; no model training.
Run from project root, or supply --root and --archives for ZIP inputs.
"""
import argparse
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path.cwd())
p.add_argument('--archives',type=Path,help='Folder containing final report ZIP archives')
p.add_argument('--out',type=Path)
a=p.parse_args(); out=a.out or a.root/'outputs/figures/paper'; out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})
C=['#35618d','#c07835','#328477']
class Source:
 def __init__(self,kind,archive):
  self.base=a.root/'outputs/reports'/kind/'benchmark'; self.z=zipfile.ZipFile(a.archives/archive) if a.archives else None
  self.prefix=f'outputs/reports/{kind}/benchmark/'
 def read(self,name,**kw):
  if self.z:
   with self.z.open(self.prefix+name) as f:return pd.read_csv(f,**kw)
  return pd.read_csv(self.base/name,**kw)
cl=Source('models','classical_benchmark_reports.zip'); dl=Source('deep_learning','part9_6_final_reports.zip')
def primary(d):return d[d.sequence_length.eq(60)].copy()
def ev(d):return d[d.partition.eq('evaluation')].copy()
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(out/f'{name}.{ext}',dpi=600)
 plt.close(fig)
def bars(ax,labels,series,ylabel):
 x=np.arange(len(labels)); w=.8/len(series)
 for i,(name,values,errors) in enumerate(series):ax.bar(x+(i-(len(series)-1)/2)*w,values,w,yerr=errors,label=name,color=C[i],capsize=3)
 ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(frameon=False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
ex=[f'E{i}' for i in range(7,13)]; tasks=['binary','multiclass']; keys=['model_id','experiment','algorithm','task','seed','sequence_length']
c=primary(dl.read('computational_performance.csv')); b=ev(primary(dl.read('batch_inference.csv'))); l=primary(dl.read('single_sequence_latency.csv'))
assert len(c)==36 and c.model_id.is_unique and set(c.seed)=={42,123,2026}
assert c.groupby(['experiment','task']).seed.nunique().eq(3).all()
assert b.model_id.is_unique and set(b.model_id)==set(c.model_id)
assert not l.duplicated(['model_id','device']).any()
assert l.groupby('model_id').device.nunique().eq(2).all() and set(l.model_id)==set(c.model_id)
merged=c.rename(columns={'device':'training_device'}).merge(b[keys+['device','sequences_per_second']].rename(columns={'device':'batch_device'}),on=keys,validate='one_to_one')
for device in ['cpu','mps']:
 t=l[l.device.eq(device)][keys+['mean_latency_ms','p95_latency_ms']].rename(columns={k:f'{device}_{k}' for k in ['mean_latency_ms','p95_latency_ms']});merged=merged.merge(t,on=keys,validate='one_to_one')
metrics=['trainable_parameters','input_dimension','epochs_completed','training_seconds','weights_size_mib','deployment_artifact_size_mib','sequences_per_second','cpu_mean_latency_ms','mps_mean_latency_ms','cpu_p95_latency_ms','mps_p95_latency_ms']
s=merged.groupby(['experiment','algorithm','task','training_device','batch_device'])[metrics].agg(['mean','std']);s.columns=['_'.join(k) for k in s.columns];s.reset_index().to_csv(out/'recurrent_computational_summary.csv',index=False);merged.to_csv(out/'recurrent_computational_runs.csv',index=False)
print(s.round(4).to_string())
for metric,label in [('training_seconds','Training duration (s)'),('sequences_per_second','MPS sequences/s'),('deployment_artifact_size_mib','Deployment package (MiB)')]:
 fig,ax=plt.subplots(figsize=(6.8,3.3));series=[]
 for task in tasks:
  g=merged[merged.task.eq(task)].groupby('experiment')[metric].agg(['mean','std']).reindex(ex);series.append((task.capitalize(),g['mean'],g['std']))
 bars(ax,ex,series,label);save(fig,'recurrent_'+metric)
for task in tasks:
 fig,ax=plt.subplots(figsize=(6.8,3.3));series=[]
 for device in ['cpu','mps']:
  g=merged[merged.task.eq(task)].groupby('experiment')[device+'_mean_latency_ms'].agg(['mean','std']).reindex(ex);series.append((device.upper(),g['mean'],g['std']))
 bars(ax,ex,series,'Single-sequence latency (ms)');save(fig,'latency_'+task)
m=ev(primary(dl.read('model_performance.csv')));q=ev(cl.read('model_performance.csv'))
for task,metric,cm in [('binary','f1','f1'),('multiclass','macro_f1','f1_macro')]:
 fig,ax=plt.subplots(figsize=(6.8,3.3));g=m[m.task.eq(task)].groupby('experiment')[metric].agg(['mean','std']).reindex(ex);ax.bar(ex,100*g['mean'],yerr=100*g['std'],capsize=3,color=[C[0],C[0],C[2],C[2],C[1],C[1]]);ax.set_ylabel('F1 (%)' if task=='binary' else 'Macro F1 (%)');ax.set_ylim(0,105);save(fig,'recurrent_ablation_'+task)
 fig,ax=plt.subplots(figsize=(6.8,3.3));series=[]
 for alg in ['random_forest','xgboost']:
  g=q[(q.task==task)&(q.algorithm==alg)].set_index('experiment')[cm].reindex([f'E{i}' for i in range(1,7)]);series.append((alg.replace('_',' ').upper(),100*g,None))
 bars(ax,[f'E{i}' for i in range(1,7)],series,'F1 (%)' if task=='binary' else 'Macro F1 (%)');ax.set_ylim(0,105);save(fig,'classical_ablation_'+task)
# Actual evaluation confusion matrices, normalized by true class.
for task in tasks:
 d=cl.read(f'E6__xgboost__{task}__evaluation__confusion.csv',index_col=0);v=d.to_numpy();r=v/v.sum(axis=1,keepdims=True)*100
 fig,ax=plt.subplots(figsize=(6.4,5 if task=='multiclass' else 3.4));im=ax.imshow(r,vmin=0,vmax=100,cmap='Blues');labels=['REF','MOL','MSD','TRD','VIB','THM','COM'] if len(d)==7 else list(d.index);ax.set_xticks(range(len(d)),labels);ax.set_yticks(range(len(d)),labels);ax.set_xlabel('Predicted class');ax.set_ylabel('True class');
 for i,j in np.ndindex(v.shape):ax.text(j,i,f'{v[i,j]}\n({r[i,j]:.1f}%)',ha='center',va='center',fontsize=8,color='white' if r[i,j]>55 else 'black')
 fig.colorbar(im,ax=ax,label='Row percentage');save(fig,'confusion_'+task)
# Severity profile and actual ROC curve.
d=ev(cl.read('severity_performance.csv'));fig,ax=plt.subplots(figsize=(5.6,3.4))
for task,metric,label in [('binary','anomaly_detection_recall','Binary recall'),('multiclass','anomaly_detection_recall','Multiclass anomaly recall'),('multiclass','correct_class_recall','Correct category recall')]:
 g=d[(d.experiment=='E6')&(d.algorithm=='xgboost')&(d.task==task)].set_index('severity').reindex(['mild','moderate','severe']);ax.plot(['Mild','Moderate','Severe'],100*g[metric],marker='o',linestyle=':', label=label)
ax.set_ylabel('Recall (%)');ax.set_ylim(0,105);ax.legend(frameon=False);save(fig,'severity')
# Learning curves: all seeds, not a selected best run.
for task in tasks:
 fig,axes=plt.subplots(2,3,figsize=(10,5.6),sharex=True,sharey=True)
 for ax,e in zip(axes.flat,ex):
  for _,row in c[(c.experiment==e)&(c.task==task)].sort_values('seed').iterrows():
   h=dl.read(f'individual/{row.model_id}/learning_curve.csv');ax.plot(h.epoch,h.calibration_f1,label=str(row.seed));ax.axvline(row.best_epoch,color=ax.lines[-1].get_color(),alpha=.25,ls=':')
  ax.set_title(e);ax.set_ylim(0,1.05);ax.set_xlabel('Epoch');ax.set_ylabel('Calibration F1');ax.legend(frameon=False,fontsize=7)
 fig.tight_layout();save(fig,'learning_curves_'+task)
# Qualitative matched episode traces, deterministic first pair per category.
# Optional parquet support: only runs if prediction files and engine are available.
def prediction(kind,archive,model):
 name=f'outputs/predictions/{kind}/benchmark/{model}__evaluation.parquet'
 if a.archives:
  import io
  with zipfile.ZipFile(a.archives/archive) as z:return pd.read_parquet(io.BytesIO(z.read(name)))
 return pd.read_parquet(a.root/name)
try:
 pred=prediction('models','classical_evaluation_predictions.zip','E6__xgboost__binary')
 print('Prediction columns:',list(pred.columns))
 # Use the saved anomaly score, not a newly fitted model.
 required=['pair_id','parent_timestamp','true_target','scenario_class_name','predicted_anomaly_score']
 if not set(required).issubset(pred.columns):raise ValueError('Missing episode fields: '+str(set(required)-set(pred.columns)))
 threshold=float(q[(q.model_id=='E6__xgboost__binary')&(q.partition=='evaluation')].threshold.iloc[0]); pred['parent_timestamp']=pd.to_datetime(pred.parent_timestamp,utc=True)
 for category,g in pred[pred.true_target.eq(1)].groupby('scenario_class_name'):
  pair=sorted(g.pair_id.unique(),key=str)[0];d=pred[pred.pair_id.eq(pair)];fig,ax=plt.subplots(figsize=(6.8,3.2));origin=d.parent_timestamp.min()
  for target,label in [(0,'Matched reference'),(1,'Synthetic abnormal')]:
   t=d[d.true_target.eq(target)].sort_values('parent_timestamp');x=(t.parent_timestamp-origin).dt.total_seconds().to_numpy();y=t.predicted_anomaly_score.to_numpy(); breaks=np.flatnonzero(np.diff(x)>1)+1
   for i,idx in enumerate(np.split(np.arange(len(x)),breaks)):ax.plot(x[idx],y[idx],label=label if i==0 else None,color=C[target])
  ax.axhline(threshold,ls='--',color='black',label='Calibration threshold');ax.set_ylim(-.03,1.03);ax.set_xlabel('Elapsed time from first labeled endpoint (s)');ax.set_ylabel('Abnormality score');ax.legend(frameon=False);save(fig,'episode_'+str(category).replace('/','_'))
except (ImportError,FileNotFoundError,KeyError,ValueError) as err:print('Episode plots skipped:',err)
print('Outputs:',out)
