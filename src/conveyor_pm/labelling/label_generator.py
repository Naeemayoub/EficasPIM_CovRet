import numpy as np


def label_episode(frame,record,intensity,effective,class_id,reference=False):
    out=frame.copy(); active=(intensity>0)&effective
    out['parent_segment_id']=out['segment_id']; out['parent_timestamp']=out['timestamp']
    out['pair_id']=record['pair_id']; out['scenario_episode_id']=record['pair_id']+('_ref' if reference else '_syn')
    out['segment_id']=out['scenario_episode_id']; out['scenario_class_id']=np.where(active,0 if reference else class_id,-1)
    out['synthetic_anomaly_label']=np.where(active,0 if reference else 1,-1)
    out['scenario_class_name']='reference' if reference else record['scenario']; out['scenario_severity']='reference' if reference else record['severity']
    out['scenario_intensity']=0.0 if reference else intensity
    out['supervised_eligible']=active
    return out
