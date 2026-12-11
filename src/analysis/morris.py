"""Elementary effects and seed-noise diagnostics for paired contrasts."""
import numpy as np
import pandas as pd
from src.experiments.design import FACTORS,SECONDARY_CONTRASTS
CONTRASTS=SECONDARY_CONTRASTS
PRIMARY=['co_development_score','mean_error_severity']
METRICS=PRIMARY+['P_VE','P_EE']
def elementary_effects(design,means,seed_contrasts,contrasts=None):
    rows=[]
    for trajectory,group in design.groupby('trajectory'):
        for before,after in zip(group.iloc[:-1].itertuples(),group.iloc[1:].itertuples()):
            factor=after.changed_factor
            delta=getattr(after,'u_'+factor)-getattr(before,'u_'+factor)
            assert np.isclose(abs(delta),2/3)
            for contrast in (contrasts or CONTRASTS):
                a=means.loc[(before.setting,contrast)]
                b=means.loc[(after.setting,contrast)]
                for metric in METRICS:
                    ee=(b[metric]-a[metric])/delta
                    row=dict(trajectory=trajectory,factor=factor,contrast=contrast,metric=metric,
                        elementary_effect=ee,seed_noise_se=np.nan,first_half=np.nan,second_half=np.nan)
                    if metric in PRIMARY:
                        left=seed_contrasts[(seed_contrasts.setting==before.setting)&seed_contrasts.contrast.eq(contrast)].set_index('seed')[metric]
                        right=seed_contrasts[(seed_contrasts.setting==after.setting)&seed_contrasts.contrast.eq(contrast)].set_index('seed')[metric]
                        values=((right-left)/delta).sort_index().to_numpy()
                        row.update(seed_noise_se=np.std(values,ddof=1)/np.sqrt(len(values)),
                            first_half=float(values[:max(1,len(values)//2)].mean()),second_half=float(values[max(1,len(values)//2):].mean()))
                    rows.append(row)
    return pd.DataFrame(rows)
