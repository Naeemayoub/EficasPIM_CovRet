"""Common endpoint evaluation, stratified matched-pair bootstrap; no fitting."""
import argparse, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statistical_analysis import metrics_from_confusion

def run(inputs, out, draws=5000, classical_runs=1):
    out.mkdir(parents=True, exist_ok=True)
    summary=pd.read_csv(out/'all_models_comparison.csv')
    rows=[]; diffs=[]; daily=[]; audits=[]
    for task in ('binary','multiclass'):
        k=2 if task=='binary' else 7
        metric='f1' if k==2 else 'f1_macro'
        groups={}; canonical=None
        keys=['scenario_episode_id','parent_timestamp']; meta=['pair_id','acquisition_date','reference_partition','true_target']
        for kind, archive in [('models','classical_evaluation_predictions.zip'),('deep_learning','part9_6_L60_predictions.zip')]:
            with zipfile.ZipFile(inputs/archive) as z:
                for name in sorted(z.namelist()):
                    if not name.endswith('__evaluation.parquet') or f'__{task}__' not in name: continue
                    model=Path(name).name.removesuffix('__evaluation.parquet'); e,alg,*_=model.split('__')
                    d=pd.read_parquet(io.BytesIO(z.read(name)),columns=keys+meta+['predicted_target'])
                    d['parent_timestamp']=pd.to_datetime(d.parent_timestamp,utc=True); d['acquisition_date']=d.acquisition_date.astype(str)
                    d=d.sort_values(keys).reset_index(drop=True)
                    if len(d)!=21938 or d.isna().any().any() or d.duplicated(keys).any() or not d.reference_partition.eq('evaluation').all(): raise ValueError(f'Invalid endpoints: {model}')
                    if not d.true_target.isin(range(k)).all() or not d.predicted_target.isin(range(k)).all(): raise ValueError(f'Invalid labels: {model}')
                    if canonical is None: canonical=d[keys+meta].copy()
                    else: pd.testing.assert_frame_equal(canonical,d[keys+meta],check_dtype=False)
                    matrices=[]; dates=[]
                    for pair,g in d.groupby('pair_id',sort=True):
                        if g.scenario_episode_id.nunique()!=2 or g.acquisition_date.nunique()!=1 or set(g.true_target.eq(0))!={True,False}: raise ValueError(f'Invalid pair {pair}')
                        ref=g[g.true_target.eq(0)]; ab=g[g.true_target.ne(0)]
                        if ref.scenario_episode_id.nunique()!=1 or ab.scenario_episode_id.nunique()!=1 or sorted(ref.parent_timestamp)!=sorted(ab.parent_timestamp): raise ValueError(f'Unmatched pair {pair}')
                        matrices.append(np.bincount(k*g.true_target.astype(int)+g.predicted_target.astype(int),minlength=k*k).reshape(k,k)); dates.append(g.acquisition_date.iloc[0])
                    if len(matrices)!=54: raise ValueError('Expected 54 pairs')
                    groups.setdefault((e,alg),[]).append(np.array(matrices)); audits.append(dict(task=task,model=model,rows=len(d),pairs=54,aligned=True))
        if len(groups)!=18 or sum(map(len,groups.values()))!=18+12*classical_runs: raise ValueError('Incomplete benchmark')
        # Same bootstrap weights for every model and seed; resample pairs within acquisition dates.
        dates=np.array(dates); rng=np.random.default_rng(2026); weights=np.zeros((draws,54),int)
        for date in np.unique(dates):
            idx=np.flatnonzero(dates==date); weights[:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=draws)
        distributions={}; points={}
        for (e,alg),runs in groups.items():
            expected=3 if alg in ('lstm','gru') else classical_runs
            if len(runs)!=expected: raise ValueError('Unexpected run count')
            point=np.mean([metrics_from_confusion(m.sum(0),task)[metric] for m in runs])*100
            acc=np.mean([metrics_from_confusion(m.sum(0),task)['accuracy'] for m in runs])*100
            report=summary[(summary.experiment==e)&(summary.algorithm==alg)&(summary.task==task)].iloc[0]
            np.testing.assert_allclose([point,acc],[report.f1,report.accuracy],atol=1e-6)
            dist=np.mean([metrics_from_confusion(np.einsum('bp,pij->bij',weights,m),task)[metric] for m in runs],axis=0)*100
            distributions[e,alg]=dist; points[e,alg]=point
            lo,hi=np.percentile(dist,[2.5,97.5]); rows.append(dict(task=task,experiment=e,algorithm=alg,runs=expected,f1=point,ci_low=lo,ci_high=hi))
            for date in np.unique(dates):
                value=np.mean([metrics_from_confusion(m[dates!=date].sum(0),task)[metric] for m in runs])*100
                daily.append(dict(task=task,experiment=e,algorithm=alg,excluded_date=date,f1=value))
        for (e,alg),dist in distributions.items():
            delta=distributions['E6','xgboost']-dist; lo,hi=np.percentile(delta,[2.5,97.5]); diffs.append(dict(task=task,experiment=e,algorithm=alg,delta_pp=points['E6','xgboost']-points[e,alg],ci_low=lo,ci_high=hi))
    for name,data in [('bootstrap_intervals',rows),('paired_differences',diffs),('leave_one_date_out',daily),('endpoint_audit',audits)]: pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
    for task in ('binary','multiclass'):
        for name,data,metric in [('common_ci',rows,'f1'),('paired_delta',diffs,'delta_pp')]:
            g=pd.DataFrame(data).query('task == @task').copy(); g['order']=g.experiment.str[1:].astype(int); g=g.sort_values(['order','algorithm']); y=np.arange(len(g)); fig,ax=plt.subplots(figsize=(7.5,6.8));
            for i,(_,r) in enumerate(g.iterrows()):
                color='#176b68' if (r.experiment,r.algorithm)==('E6','xgboost') else '#52677c'; ax.hlines(i,r.ci_low,r.ci_high,color=color); ax.plot(r[metric],i,'o',color=color,ms=5)
            ax.set_yticks(y,[f'{r.experiment} {r.algorithm.replace("random_forest","RF")}' for _,r in g.iterrows()]); ax.invert_yaxis(); ax.set_xlabel('F1 (%)' if metric=='f1' else 'Proposed minus comparator F1 (percentage points)'); ax.grid(axis='x',alpha=.2)
            if metric!='f1': ax.axvline(0,color='black',lw=.8)
            fig.tight_layout()
            for ext in ('pdf','svg','png'): fig.savefig(out/f'{name}_{task}.{ext}',dpi=600)
            plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--inputs',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--draws',type=int,default=5000); a=p.parse_args(); run(a.inputs,a.out,a.draws)
