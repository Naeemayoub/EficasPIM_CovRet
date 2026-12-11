import numpy as np
import pandas as pd


def profile(config):
    w,o,s,r,p = [int(config[k+'_seconds']) for k in ('warmup','onset','sustained','recovery','post_recovery')]
    if min(w,o,s,r,p)<1:
        raise ValueError('All phases must be positive')
    return np.r_[np.zeros(w),np.arange(1,o+1)/o,np.ones(s),np.arange(r,0,-1)/(r+1),np.zeros(p)]


def perturb(frame, specs, columns, severity, intensity, sign):
    out=frame.copy()
    changed=np.zeros(len(frame),dtype=bool)
    for sensor,spec in specs.items():
        col=columns[sensor]
        x=frame[col].to_numpy(dtype=float,na_value=np.nan,copy=True)
        v=float(spec[severity]); op=spec['operation']
        if op=='multiply': y=x*(1+(v-1)*intensity)
        elif op=='add': y=x+v*intensity
        elif op=='signed_fraction': y=x*(1+sign*v*intensity)
        else: raise ValueError(op)
        if not np.array_equal(np.isnan(x),np.isnan(y)) or np.isinf(y).any(): raise ValueError('Invalid perturbation')
        changed |= np.isfinite(x)&np.isfinite(y)&(x!=y)
        out[col]=y
        # Keep measured representations coherent; offline reconstructed values are not predictors.
        base=col.removesuffix('_valid')
        for alias in (base,base+'_corrected'):
            if alias in out:
                old=out[alias].to_numpy(dtype=float,na_value=np.nan,copy=True)
                mask=np.isfinite(x)&np.isfinite(old)&(intensity>0)
                old[mask]=y[mask]; out[alias]=old
    return out,changed
