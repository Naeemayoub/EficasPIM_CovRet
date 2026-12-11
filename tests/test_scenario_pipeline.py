import numpy as np
import pandas as pd
from src.conveyor_pm.labelling.label_generator import label_episode

def test_matched_labels():
    x=pd.DataFrame({'segment_id':['a']*3,'timestamp':pd.date_range('2024-01-01',periods=3,freq='s')}); rec={'pair_id':'p','scenario':'motor','severity':'mild'}
    a=label_episode(x,rec,np.array([0,1,1]),np.array([False,True,False]),1)
    b=label_episode(x,rec,np.array([0,1,1]),np.array([False,True,False]),1,True)
    assert a.scenario_class_id.tolist()==[-1,1,-1] and b.scenario_class_id.tolist()==[-1,0,-1]
    assert a.segment_id.iloc[0]!=b.segment_id.iloc[0]
