import numpy as np
import pandas as pd
from .perturbation_models import profile


def allocate(data,cfg):
    rng=np.random.default_rng(cfg['random_seed']); g=profile(cfg['episode']); n=len(g); active=g>0
    blocks=[]
    for (part,date,seg),group in data.groupby(['reference_partition','acquisition_date','segment_id'],sort=True):
        idx=group.index.to_numpy(); ts=group.timestamp
        cuts=np.flatnonzero(ts.diff().dt.total_seconds().fillna(1).to_numpy()!=1)
        for run in np.split(idx,cuts):
            for i in range(0,len(run)-n+1,n): blocks.append((part,date,seg,run[i:i+n]))
    rng.shuffle(blocks); used=set(); records=[]; shortfalls=[]
    for part,count in cfg['generation']['requested_episodes_per_class_per_severity'].items():
        tasks=[(name,sev) for _ in range(count) for name,spec in cfg['classes'].items() if spec['class_id']!=0 for sev in cfg['generation']['severity_levels']]
        for name,sev in tasks:
            spec=cfg['classes'][name]; selected=None
            for j,(p,date,seg,idx) in enumerate(blocks):
                if p!=part or j in used: continue
                a=data.loc[idx[active]]; cols=cfg['columns']; cov=cfg['sampling']['minimum_signal_coverage']
                running=(a[cols['motor_speed']]>cfg['sampling']['minimum_motor_speed_rpm'])&(a[cols['motor_frequency']]>=cfg['sampling']['minimum_motor_frequency_hz'])
                if running.fillna(False).mean()<cov: continue
                good=True
                for sensor,rule in spec['perturbations'].items():
                    x=a[cols[sensor]]; valid=x.notna()
                    if rule['operation']!='add': valid &= x.ne(0)
                    if valid.mean()<cov: good=False; break
                if good: selected=j; break
            if selected is None: shortfalls.append(dict(partition=part,scenario=name,severity=sev)); continue
            used.add(selected); p,date,seg,idx=blocks[selected]
            records.append(dict(pair_id=f'pair_{len(records):05d}',partition=p,date=str(date),parent_segment_id=seg,indices=idx,scenario=name,severity=sev,sign=int(rng.choice([-1,1]))))
    return records,shortfalls
