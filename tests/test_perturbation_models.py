import numpy as np
import pandas as pd
from src.conveyor_pm.labelling.perturbation_models import profile,perturb

def test_profile():
    g=profile(dict(warmup_seconds=300,onset_seconds=30,sustained_seconds=120,recovery_seconds=60,post_recovery_seconds=300))
    assert len(g)==810 and (g>0).sum()==210 and g.max()==1

def test_missingness_and_copy():
    x=pd.DataFrame({'x_valid':[1.,np.nan,2.]}); y,changed=perturb(x,{'x':{'operation':'multiply','mild':2}},{'x':'x_valid'},'mild',np.array([0,1,1]),1)
    assert y.x_valid.iloc[2]==4 and np.isnan(y.x_valid.iloc[1]) and x.x_valid.iloc[2]==2
    assert changed.tolist()==[False,False,True]
