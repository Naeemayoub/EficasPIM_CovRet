import numpy as np
import pandas as pd
from ..feature_engineering import feature_pipeline as fp
from ..physics_models import motor_model as mm, conveyor_model as cm, vibration_model as vm
from ..preprocessing.operating_conditions import identify_operating_conditions


def regenerate(data,config_path):
    pipeline=fp.FeaturePipeline(config_path,mode='causal')
    data=identify_operating_conditions(data,motor_speed_column='motor_speed_rpm_valid',encoder_speed_column='encoder_rpm_valid',allow_imputed_speed=True)
    fp.validate_integrated_input(data)
    for name in fp.EXECUTION_ORDER:
        data=pipeline.run_module(data,name,getattr(fp,'generate_'+name+'_features'))
    return data


def fit_references(original,cfg):
    m=mm.prepare_motor_reference_data(original,cfg['motor_reference']); c=cm.prepare_conveyor_reference_data(original,cfg['conveyor_reference']); v=vm.prepare_vibration_reference_data(original,cfg['vibration_reference'])
    return ([mm.fit_motor_candidate(m.loc[m.partition.eq('train')],mid,eq,cfg['motor_reference']) for mid,eq in [('M1','affine'),('M2','affine'),('M3A','quadratic')]],cm.fit_conveyor_reference(c.loc[c.partition.eq('train')],'C2',cfg['conveyor_reference']),[vm.fit_vibration_reference(v.loc[v.partition.eq('train')],'V0',target,cfg['vibration_reference']) for target in ('impact','fatigue')])


def residual_features(data,cfg,models):
    m=mm.prepare_motor_reference_data(data,cfg['motor_reference']); c=cm.prepare_conveyor_reference_data(data,cfg['conveyor_reference']); v=vm.prepare_vibration_reference_data(data,cfg['vibration_reference'])
    out=pd.DataFrame(index=data.index)
    for name,model in zip(('motor_voltage','motor_speed','motor_current'),models[0]): out['scenario_phys_'+name]=model.predict(m)['residual']
    out['scenario_phys_conveyor_encoder']=cm.predict_conveyor_reference(models[1],c,cfg['conveyor_reference'])['residual_rpm']
    for name,model in zip(('impact','fatigue'),models[2]): out['scenario_phys_vibration_'+name]=model.predict(v)['transformed_residual']
    for name,col in [('internal','temperature_internal_c_valid'),('vibration','temperature_vibration_sensor_c_valid')]:
        out['scenario_phys_thermal_'+name+'_300s']=data[col]-data.groupby('segment_id',sort=False)[col].shift(300)
    return out
