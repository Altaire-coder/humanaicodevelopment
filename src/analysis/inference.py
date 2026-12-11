"""Predeclared paired-run statistics; no composite-risk decisions."""
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def paired_mean_test(difference,family_size):
    x=np.asarray(difference,dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Complete finite paired outcomes are required')
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else np.nan
    if se==0:
        p=1. if mean==0 else 0.
    else:
        p=float(stats.ttest_1samp(x,0.).pvalue)
    half=float(stats.t.ppf(1-.05/(2*family_size),len(x)-1)*se)
    return dict(n_pairs=len(x),difference=mean,standard_error=se,p_value=p,
        simultaneous_ci_low=mean-half,simultaneous_ci_high=mean+half)


def holm_adjust(values):
    values=np.asarray(values,dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('All prespecified tests must have finite p-values')
    return multipletests(values,alpha=.05,method='holm')[1]


def transition_estimate(counts,denominators,rng,draws=10000):
    count=np.asarray(counts,dtype=float)
    den=np.asarray(denominators,dtype=float)
    if np.any(count>den) or np.any(count<0) or np.any(den<0):
        raise ValueError('Invalid transition counts')
    total=float(den.sum())
    estimate=float(count.sum()/total) if total else np.nan
    out=dict(count=int(count.sum()),denominator=int(total),runs=len(count),
        defined_runs=int((den>0).sum()),estimate=estimate,ci_low=np.nan,ci_high=np.nan)
    if not total:
        return dict(**out,interval_status='no_parent_denominator')
    if estimate in [0.,1.]:
        return dict(**out,interval_status='boundary_degenerate')
    ix=rng.integers(0,len(count),size=(draws,len(count)))
    d=den[ix].sum(axis=1)
    rates=np.divide(count[ix].sum(axis=1),d,out=np.full(draws,np.nan),where=d>0)
    if np.isfinite(rates).mean()<.95:
        return dict(**out,interval_status='sparse_parent_denominator')
    low,high=np.nanquantile(rates,[.025,.975])
    out.update(ci_low=low,ci_high=high)
    return dict(**out,interval_status='paired_run_bootstrap')


def transition_difference(count0,den0,count1,den1,rng,draws=10000):
    arrays=[np.asarray(x,dtype=float) for x in [count0,den0,count1,den1]]
    if len({len(x) for x in arrays})!=1:
        raise ValueError('Transition arrays must retain all matched runs')
    c0,d0,c1,d1=arrays
    a=c0.sum()/d0.sum() if d0.sum() else np.nan
    b=c1.sum()/d1.sum() if d1.sum() else np.nan
    out=dict(n_pairs=len(c0),reference_count=int(c0.sum()),reference_denominator=int(d0.sum()),
        treatment_count=int(c1.sum()),treatment_denominator=int(d1.sum()),
        reference_defined_runs=int((d0>0).sum()),treatment_defined_runs=int((d1>0).sum()),
        difference=b-a,ci_low=np.nan,ci_high=np.nan)
    if not np.isfinite(a) or not np.isfinite(b):
        return dict(**out,interval_status='no_parent_denominator')
    if a in [0.,1.] or b in [0.,1.]:
        return dict(**out,interval_status='boundary_degenerate')
    ix=rng.integers(0,len(c0),size=(draws,len(c0)))
    da,db=d0[ix].sum(axis=1),d1[ix].sum(axis=1)
    valid=(da>0)&(db>0)
    if valid.mean()<.95:
        return dict(**out,interval_status='sparse_parent_denominator')
    delta=c1[ix][valid].sum(axis=1)/db[valid]-c0[ix][valid].sum(axis=1)/da[valid]
    out.update(ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)))
    return dict(**out,interval_status='paired_run_bootstrap')
