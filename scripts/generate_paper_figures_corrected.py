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
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(out/f'{name}.{ext}',dpi=600)
 plt.close(fig)
def bars(ax,labels,series,ylabel):
 x=np.arange(len(labels)); w=.8/len(series)
 for i,(name,values,errors) in enumerate(series):ax.bar(x+(i-(len(series)-1)/2)*w,values,w,yerr=errors,label=name,color=C[i],capsize=3)
 ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.legend(frameon=False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)

RUNS=[("models",f"equal_{s}",s,0) for s in (42,123,2026)]+[
 ("deep_learning","equal",None,60),("deep_learning","equal_L300",None,300)]
archive=zipfile.ZipFile(a.archives/"02_benchmark_reports.zip") if a.archives else None
def read(run,name,**kw):
    family,tag,seed,length=run
    path=f"outputs/reports/{family}/{tag}/{name}"
    if archive:
        with archive.open(path) as f: return pd.read_csv(f,**kw)
    return pd.read_csv(a.root/path,**kw)
def load(name,runs=RUNS):
    frames=[]
    for run in runs:
        d=read(run,name)
        if run[2] is not None: d["seed"]=run[2]
        d["sequence_length"]=run[3]
        d["run_name"]=run[1]
        frames.append(d)
    return pd.concat(frames,ignore_index=True)
def ev(d): return d[d.partition.eq("evaluation")].copy()
keys=["experiment","algorithm","task","seed","sequence_length"]
group=["experiment","algorithm","task","sequence_length"]
tasks=["binary","multiclass"]
m=load("model_performance.csv")
c=load("computational_performance.csv")
if len(m)!=432 or len(c)!=144 or m.duplicated(keys+["partition"]).any() or c.duplicated(keys).any():
    raise ValueError("Incomplete or duplicate benchmark records")
e=ev(m)
if len(e)!=144 or set(e.seed)!={42,123,2026} or not e.groupby(group).seed.nunique().eq(3).all():
    raise ValueError("Expected three seeds per evaluation configuration")
if set(map(tuple,e[keys].to_numpy()))!=set(map(tuple,c[keys].to_numpy())):
    raise ValueError("Performance and computational model IDs differ")
e["score"]=e.f1.where(e.task.eq("binary"),e.f1_macro.combine_first(e.macro_f1))
if not np.isfinite(e.score).all(): raise ValueError("Missing F1 scores")
e["label"]=e.experiment+" "+e.algorithm.replace({"random_forest":"RF","xgboost":"XGB","lstm":"LSTM","gru":"GRU"})+e.sequence_length.map(lambda x:f" L{x}" if x else "")
s=e.groupby(group+["label"]).score.agg(["mean","std"]).reset_index()
s.to_csv(out/"evaluation_summary.csv",index=False)
e.to_csv(out/"evaluation_runs.csv",index=False)
ex=[f"E{i}" for i in range(7,13)]
def grouped_plot(data,metric,category,levels,labels,name,ylabel,scale=1):
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    series=[]
    for level in levels:
        g=data[data[category].eq(level)].groupby("experiment")[metric].agg(["mean","std"]).reindex(labels)
        series.append((str(level),scale*g["mean"],scale*g["std"]))
    bars(ax,labels,series,ylabel)
    if metric=="score": ax.set_ylim(0,105)
    fig.tight_layout();save(fig,name)
for task in tasks:
    t=e[e.task.eq(task)]
    ylabel="Binary F1 (%)" if task=="binary" else "Macro F1 (%)"
    grouped_plot(t[t.sequence_length.eq(0)],"score","algorithm",["random_forest","xgboost"],[f"E{i}" for i in range(1,7)],"classical_ablation_"+task,ylabel,100)
    grouped_plot(t[t.sequence_length.gt(0)],"score","sequence_length",[60,300],ex,"recurrent_ablation_"+task,ylabel,100)
    g=s[s.task.eq(task)].sort_values("mean")
    fig,ax=plt.subplots(figsize=(7.1,8))
    ax.barh(g.label,100*g["mean"],xerr=100*g["std"],capsize=2,color=[C[1] if x=="E6 XGB" else C[0] for x in g.label])
    ax.set_xlabel(ylabel);ax.set_xlim(0,105);fig.tight_layout();save(fig,"all_models_"+task)
contrasts=[]
for task in tasks:
    t=e[e.task.eq(task)]
    def delta(kind,label,ea,eb,la,lb,alg):
        x=t[(t.experiment==ea)&(t.sequence_length==la)&(t.algorithm==alg)].set_index("seed").score
        y=t[(t.experiment==eb)&(t.sequence_length==lb)&(t.algorithm==alg)].set_index("seed").score
        d=100*(y-x)
        if len(d)!=3 or d.isna().any(): raise ValueError("Unmatched seeds")
        contrasts.append(dict(kind=kind,label=label,task=task,mean=d.mean(),std=d.std()))
    for length in (60,300):
        for alg,base,phys,vision in [("lstm","E7","E9","E11"),("gru","E8","E10","E12")]:
            label=f"{alg.upper()} L{length}"
            delta("physics",label,base,phys,length,length,alg)
            delta("vision",label,phys,vision,length,length,alg)
    for i in range(7,13):
        delta("length",f"E{i}",f"E{i}",f"E{i}",60,300,"lstm" if i%2 else "gru")
d=pd.DataFrame(contrasts);d.to_csv(out/"paired_ablations.csv",index=False)
for kind in d.kind.unique():
    g=d[d.kind.eq(kind)]; labels=list(g.label.unique())
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    bars(ax,labels,[(task,g[g.task.eq(task)].set_index("label").loc[labels,"mean"],g[g.task.eq(task)].set_index("label").loc[labels,"std"]) for task in tasks],"F1 change (percentage points)")
    ax.axhline(0,color="black",lw=.8);fig.tight_layout();save(fig,kind+"_ablation")
# Recurrent computational measurements, retaining sequence length and device.
r=c[c.sequence_length.gt(0)].copy()
b=ev(load("batch_inference.csv",RUNS[-2:]))
l=load("single_sequence_latency.csv",RUNS[-2:])
r=r.rename(columns={"device":"training_device"}).merge(b[keys+["device","sequences_per_second"]].rename(columns={"device":"batch_device"}),on=keys,validate="one_to_one")
for device in ("cpu","mps"):
    t=l[l.device.eq(device)][keys+["mean_latency_ms","p95_latency_ms"]].rename(columns={k:f"{device}_{k}" for k in ["mean_latency_ms","p95_latency_ms"]})
    r=r.merge(t,on=keys,validate="one_to_one",how="left")
if len(r)!=72: raise ValueError("Missing recurrent computational records")
r.to_csv(out/"recurrent_computational_runs.csv",index=False)
metrics=["training_seconds","deployment_artifact_size_mib","sequences_per_second","cpu_mean_latency_ms","mps_mean_latency_ms"]
r.groupby(group+["training_device","batch_device"])[metrics].agg(["mean","std"]).to_csv(out/"recurrent_computational_summary.csv")
for task in tasks:
    for metric,label in zip(metrics,["Training duration (s)","Deployment package (MiB)","Batch sequences/s","CPU single-sequence latency (ms)","MPS single-sequence latency (ms)"]):
        grouped_plot(r[r.task.eq(task)],metric,"sequence_length",[60,300],ex,metric+"_"+task,label)
# Classical training and storage (separate packaging from recurrent).
for task in tasks:
    for metric,label in [("training_seconds","Training duration (s)"),("model_size_mib","Stored model (MiB)")]:
        grouped_plot(c[(c.task==task)&(c.sequence_length==0)],metric,"algorithm",["random_forest","xgboost"],[f"E{i}" for i in range(1,7)],"classical_"+metric+"_"+task,label)
# Confusion matrices sum repeated predictions across seeds, not unique observations.
for task in tasks:
    matrices=[read(run,f"E6__xgboost__{task}__evaluation__confusion.csv",index_col=0) for run in RUNS[:3]]
    if any(not x.index.equals(matrices[0].index) or not x.columns.equals(matrices[0].columns) for x in matrices): raise ValueError("Confusion labels differ")
    v=sum(x.to_numpy() for x in matrices); norm=100*v/v.sum(axis=1,keepdims=True)
    fig,ax=plt.subplots(figsize=(6.4,5 if task=="multiclass" else 3.4))
    im=ax.imshow(norm,vmin=0,vmax=100,cmap="Blues")
    labels=["REF","MOL","MSD","TRD","VIB","THM","COM"] if len(v)==7 else ["Reference","Abnormal"]
    ax.set_xticks(range(len(v)),labels);ax.set_yticks(range(len(v)),labels)
    ax.set_xlabel("Predicted class");ax.set_ylabel("True class")
    for i,j in np.ndindex(v.shape): ax.text(j,i,f"{norm[i,j]:.1f}%",ha="center",va="center",fontsize=8,color="white" if norm[i,j]>55 else "black")
    fig.colorbar(im,ax=ax,label="Row percentage (three seeds)");save(fig,"confusion_"+task)
sev=ev(load("severity_performance.csv",RUNS[:3]))
sev=sev[(sev.experiment=="E6")&(sev.algorithm=="xgboost")]
fig,ax=plt.subplots(figsize=(6,3.5))
for task,metric,label in [("binary","anomaly_detection_recall","Binary recall"),("multiclass","anomaly_detection_recall","Multiclass anomaly recall"),("multiclass","correct_class_recall","Correct category recall")]:
    g=sev[sev.task.eq(task)].groupby("severity")[metric].agg(["mean","std"]).reindex(["mild","moderate","severe"])
    ax.errorbar(["Mild","Moderate","Severe"],100*g["mean"],yerr=100*g["std"],marker="o",capsize=3,label=label)
ax.set_ylabel("Recall (%)");ax.set_ylim(0,105);ax.legend(frameon=False);save(fig,"severity")
for length,run in zip((60,300),RUNS[-2:]):
    for task in tasks:
        fig,axes=plt.subplots(2,3,figsize=(10,5.6),sharex=True,sharey=True)
        for ax,experiment in zip(axes.flat,ex):
            for row in r[(r.task==task)&(r.sequence_length==length)&(r.experiment==experiment)].sort_values("seed").itertuples():
                h=read(run,f"individual/{row.model_id}/learning_curve.csv")
                ax.plot(h.epoch,h.calibration_f1,label=str(row.seed));ax.axvline(row.best_epoch,color=ax.lines[-1].get_color(),alpha=.25,ls=":")
            ax.set_title(experiment);ax.set_ylim(0,1.05);ax.set_xlabel("Epoch");ax.set_ylabel("Calibration F1");ax.legend(fontsize=7)
        fig.tight_layout();save(fig,f"learning_curves_{task}_L{length}")
if archive: archive.close()
print("Verified 144 models; outputs:",out)
