import numpy as np
import pandas as pd
import pytest
from src.conveyor_pm.physics_models.physics_feature_pipeline import integrate, build_registry

@pytest.fixture
def inputs():
    t = pd.date_range('2024-01-01', periods=6, freq='D', tz='UTC')
    meta = pd.DataFrame(dict(timestamp=t, segment_id=['a','a','b','b','c','c'], acquisition_date=t.strftime('%Y-%m-%d'), data_available_timestamp=t+pd.Timedelta(seconds=1), reference_partition=['train']*2+['calibration']*2+['evaluation']*2))
    f = meta.drop(columns='reference_partition').assign(x=[1.,2.,3.,4.,5.,6.], xcopy=[1.,2.,0.,0.,0.,0.], constant=1.)
    p = meta.drop(columns='data_available_timestamp')
    r = meta.assign(phys_norm_motor_voltage_residual=[1.,np.nan,2.,3.,4.,5.])
    h = meta.assign(phys_hi7_rms_calibrated_anomaly_score=[1.,np.nan,2.,3.,4.,5.])
    return [f,p,r,h]

def test_alignment(inputs):
    inputs[2] = inputs[2].iloc[::-1]
    data,_ = integrate(*inputs)
    assert len(data)==6
    assert data.phys_norm_motor_voltage_residual.iloc[0]==1
    assert pd.isna(data.phys_norm_motor_voltage_residual.iloc[1])

def test_duplicate_keys(inputs):
    inputs[2] = pd.concat([inputs[2],inputs[2].iloc[:1]])
    with pytest.raises(ValueError,match='duplicate keys'): integrate(*inputs)

def test_missing_keys(inputs):
    inputs[3] = inputs[3].iloc[:-1]
    with pytest.raises(ValueError,match='keys differ'): integrate(*inputs)

def test_metadata_mismatch(inputs):
    inputs[3].loc[0,'acquisition_date']='2023-12-31'
    with pytest.raises(ValueError,match='metadata mismatch'): integrate(*inputs)

def test_availability(inputs):
    inputs[3]['data_available_timestamp'] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError,match='availability'): integrate(*inputs)

def test_collision(inputs):
    inputs[3]['x']=0
    with pytest.raises(ValueError,match='collision'): integrate(*inputs)

def test_partition_overlap(inputs):
    for i in [0,1,2,3]: inputs[i].loc[2,'segment_id']='a'
    with pytest.raises(ValueError,match='Partition overlap'): integrate(*inputs)

def test_registry(inputs):
    data,prov=integrate(*inputs)
    reg=build_registry(data,prov,dict(mode='causal',candidate_predictors=['x','xcopy','constant','phys_hi7_rms_calibrated_anomaly_score']))
    assert reg.loc[reg.ml_candidate,'column'].tolist()==['x']
    assert reg.set_index('column').loc['xcopy','training_duplicate_of']=='x'

def test_infinity(inputs):
    inputs[0].loc[0,'x']=np.inf
    data,prov=integrate(*inputs)
    with pytest.raises(ValueError,match='Infinite'): build_registry(data,prov,dict(mode='causal',candidate_predictors=['x']))

def test_manifest_missing(inputs):
    data,prov=integrate(*inputs)
    with pytest.raises(ValueError,match='manifest'): build_registry(data,prov,dict(mode='causal',candidate_predictors=['missing']))
