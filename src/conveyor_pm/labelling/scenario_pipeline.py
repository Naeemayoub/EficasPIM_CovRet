import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from .scenario_generator import allocate
from .perturbation_models import profile,perturb
from .label_generator import label_episode
from .scenario_feature_pipeline import regenerate,fit_references,residual_features
from ..feature_engineering.feature_pipeline import atomic_write_parquet


def run(root):
    root=Path(root); cfg=yaml.safe_load((root/'configs/scenarios.yaml').read_text())['scenario_generation']; physics=yaml.safe_load((root/'configs/physics.yaml').read_text()); st=cfg['storage']
    report=root/st['report_directory']; dest=root/st['output_directory']; report.mkdir(parents=True,exist_ok=True); dest.mkdir(parents=True,exist_ok=True)
    keys=['segment_id','timestamp']; part=pd.read_parquet(root/st['partition_file']); part['timestamp']=pd.to_datetime(part.timestamp,utc=True)
    def attach(df):
        df['timestamp']=pd.to_datetime(df.timestamp,utc=True); df=df.drop(columns=['reference_partition'],errors='ignore')
        result=df.merge(part[keys+['reference_partition']],on=keys,how='left',validate='one_to_one')
        if len(result)!=len(part) or result.reference_partition.isna().any(): raise ValueError('Partition alignment failed')
        return result.sort_values(keys).reset_index(drop=True)
    data=attach(pd.read_parquet(root/st['preprocessed_file'])); records,shortfalls=allocate(data,cfg)
    pd.DataFrame(shortfalls,columns=['partition','scenario','severity']).to_csv(report/'scenario_shortfalls.csv',index=False)
    if shortfalls: raise ValueError(f'{len(shortfalls)} requested episodes unavailable; see scenario_shortfalls.csv. Reduce counts explicitly.')
    if not records: raise ValueError('No episodes')
    g=profile(cfg['episode']); episodes=[]; manifest=[]
    for rec in records:
        base=data.loc[rec['indices']].reset_index(drop=True); spec=cfg['classes'][rec['scenario']]; syn,changed=perturb(base,spec['perturbations'],cfg['columns'],rec['severity'],g,rec['sign'])
        if not changed.any(): raise ValueError('Ineffective episode')
        for frame,ref in [(base,True),(syn,False)]:
            episode=label_episode(frame,rec,g,changed,spec['class_id'],ref)
            episode['scenario_phase']=np.repeat(['warmup','onset','sustained','recovery','post_recovery'],[cfg['episode'][k+'_seconds'] for k in ('warmup','onset','sustained','recovery','post_recovery')])
            episodes.append(episode)
        manifest.append({k:v for k,v in rec.items() if k!='indices'}|{'start':base.timestamp.iloc[0],'end':base.timestamp.iloc[-1],'effective_rows':int(changed.sum())})
    del data
    measurements=pd.concat(episodes,ignore_index=True); del episodes
    atomic_write_parquet(pd.DataFrame(manifest),dest/st['scenario_manifest']); atomic_write_parquet(measurements,dest/st['measurement_filename'])
    original=attach(pd.read_parquet(root/st['feature_file'],columns=list(dict.fromkeys(keys+['acquisition_date']+[v for section in ('motor_reference','conveyor_reference','vibration_reference') for k,v in physics[section]['columns'].items() if k!='partition']))))
    models=fit_references(original,physics); del original
    (report/'scenario_physics_models.json').write_text(json.dumps({'motor':[m.to_dict() for m in models[0]],'conveyor':models[1].to_dict(),'vibration':[m.to_dict() for m in models[2]]},indent=2))
    # Process whole episodes in bounded batches; reference preparation requires all three partitions, so residuals are calculated after concatenation.
    candidates=json.loads((root/st['predictor_manifest']).read_text())['candidate_predictors']; meta=['timestamp','data_available_timestamp','segment_id','acquisition_date','reference_partition','parent_segment_id','parent_timestamp','pair_id','scenario_episode_id','scenario_class_id','synthetic_anomaly_label','scenario_class_name','scenario_severity','scenario_intensity','scenario_phase','supervised_eligible']; required=list(dict.fromkeys(meta+candidates+[v for section in ('motor_reference','conveyor_reference','vibration_reference') for v in physics[section]['columns'].values()]))
    chunks=[]; ids=measurements.segment_id.unique()
    for start in range(0,len(ids),12):
        batch=measurements.loc[measurements.segment_id.isin(ids[start:start+12])].reset_index(drop=True)
        featured=regenerate(batch,root/'configs/features.yaml'); chunks.append(featured[required].copy()); print(f'Feature episodes {min(start+12,len(ids))}/{len(ids)}',flush=True)
    del measurements
    features=pd.concat(chunks,ignore_index=True).sort_values(['segment_id','timestamp']).reset_index(drop=True); del chunks
    residuals=residual_features(features,physics,models); features=pd.concat([features,residuals],axis=1)
    atomic_write_parquet(features,dest/st['feature_filename']); labelled=features.loc[features.supervised_eligible].reset_index(drop=True)
    if labelled.groupby('parent_segment_id').reference_partition.nunique().gt(1).any(): raise ValueError('Parent leakage')
    if labelled.groupby(['pair_id','parent_timestamp']).size().ne(2).any(): raise ValueError('Unmatched reference')
    atomic_write_parquet(labelled,dest/st['labelled_filename'])
    labelled.groupby(['reference_partition','scenario_class_id']).size().rename('rows').reset_index().to_csv(report/'scenario_class_distribution.csv',index=False)
    labelled.groupby(['reference_partition','scenario_class_id','scenario_severity']).size().rename('rows').reset_index().to_csv(report/'scenario_severity_distribution.csv',index=False)
    labelled.groupby('reference_partition').agg(rows=('scenario_class_id','size'),episodes=('scenario_episode_id','nunique'),parents=('parent_segment_id','nunique')).to_csv(report/'scenario_partition_summary.csv')
    pd.DataFrame(manifest).to_csv(report/'scenario_perturbation_summary.csv',index=False)
    registry=pd.DataFrame([{'feature':c,'group':'physics' if c in residuals else 'causal','training_availability':float(labelled.loc[labelled.reference_partition.eq('train'),c].notna().mean())} for c in candidates+list(residuals)])
    registry.to_csv(report/'scenario_feature_registry.csv',index=False); registry.to_csv(report/'scenario_feature_availability.csv',index=False)
    (report/'scenario_predictor_manifest.json').write_text(json.dumps({'causal_predictors':candidates,'physics_predictors':list(residuals),'labels':['scenario_class_id','synthetic_anomaly_label'],'physics_fit':'original_train_only','verified_failures':False},indent=2))
    pd.DataFrame([{'check':'parent_partition_isolation','passed':True},{'check':'matched_reference','passed':True},{'check':'allocation_complete','passed':True}]).to_csv(report/'scenario_integrity.csv',index=False)
    result={'status':'completed','pairs':len(records),'measurement_rows':len(features),'labelled_rows':len(labelled),'causal_predictors':len(candidates),'physics_predictors':len(residuals.columns),'verified_failures':False,'physics_fit':'original_train_only'}
    (report/'scenario_execution_report.json').write_text(json.dumps(result,indent=2)); return result
