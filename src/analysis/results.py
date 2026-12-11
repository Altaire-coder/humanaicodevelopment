"""Matched-run summaries, planned families, and structural effect differences."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from src.analysis.inference import paired_mean_test,holm_adjust
from src.experiments.design import SECONDARY_CONTRASTS

PRIMARY=['co_development_score','mean_error_severity']
METRICS=PRIMARY+['mean_validity','mean_distortion','knowledge_final','independent_performance_final',
    'knowledge_mean','independent_performance_mean','engagement_fraction','output_AI_share','reliance_final',
    'contamination_final','K_gain_sum','K_loss_sum','K_upper_discard_sum','P_gain_sum','P_loss_sum','P_clip_sum',
    'K_ever_hit','P_ever_hit','reference_burden_early','reference_burden_late','reference_burden_change',
    'post_burden_early','post_burden_late','post_burden_change','post_performance_change']
FACTORIAL_CONTRASTS={'critic':{'F10':1,'F00':-1},'verification':{'F01':1,'F00':-1},
    'add_support':{'F11':1,'F10':-1},'critic_with_support':{'F11':1,'F01':-1},
    'interaction':{'F11':1,'F10':-1,'F01':-1,'F00':1}}


def interval(point,draws):
    finite=np.asarray(draws);finite=finite[np.isfinite(finite)]
    bounds=np.quantile(finite,[.025,.975]) if np.isfinite(point) and len(finite) else [np.nan,np.nan]
    return dict(mean=float(point),ci_low=float(bounds[0]),ci_high=float(bounds[1]),finite_bootstrap=len(finite))


def transition_interval(point,draws,boundary=False):
    result=interval(point,draws)
    status='whole_run_bootstrap'
    if not np.isfinite(point):status='no_parent_denominator'
    elif boundary:status='boundary_degenerate'
    elif result['finite_bootstrap']<.95*len(draws):status='sparse_parent_denominator'
    if status!='whole_run_bootstrap':result.update(ci_low=np.nan,ci_high=np.nan)
    return dict(**result,interval_status=status)


def analyze(directory):
    directory=Path(directory);protocol=json.loads((directory/'protocol.json').read_bytes())
    cfg=protocol['configuration'];out=directory/'analysis';out.mkdir(exist_ok=True)
    data=pd.read_parquet(directory/'simulation/outcomes.parquet');draws=cfg['analysis'].get('bootstrap_draws',10000)
    rng=np.random.default_rng(cfg['analysis'].get('bootstrap_seed',2026121102))
    levels=[];effects=[];dids=[];transitions=[];transition_effects=[]
    for (setting,regime),block in data.groupby(['setting','regime'],sort=True):
        seeds=sorted(block.seed.unique());n=len(seeds)
        if cfg['analysis'].get('bootstrap_method','multinomial')=='indices':
            ix=rng.integers(0,n,size=(draws,n));weights=np.zeros((draws,n))
            np.add.at(weights,(np.repeat(np.arange(draws),n),ix.ravel()),1/n)
        else:weights=rng.multinomial(n,np.repeat(1/n,n),size=draws)/n
        metrics=[m for m in METRICS if m in block]+[m for m in block if m.startswith('dev_')]
        values={};boots={};prob={};probboot={};identities=[]
        for (structure,family,arm),group in block.groupby(['structure','family','arm'],sort=True):
            group=group.sort_values('seed')
            if group.seed.tolist()!=seeds:raise ValueError('Incomplete matched seeds')
            identity=dict(setting=setting,regime=regime,structure=structure,family=family,arm=arm)
            key=(structure,family,arm);identities.append(key);x=group[metrics].to_numpy()
            values[key]=x;boots[key]=weights@x
            for j,metric in enumerate(metrics):levels.append(dict(**identity,metric=metric,**interval(x[:,j].mean(),boots[key][:,j])))
            for tr in ['VV','VE','EV','EE']:
                numer=group['n_'+tr].to_numpy();denom=group['den_'+tr].to_numpy()
                point=numer.sum()/denom.sum() if denom.sum() else np.nan
                d=weights@denom;b=np.divide(weights@numer,d,out=np.full(draws,np.nan),where=d>0)
                prob[key,tr]=point;probboot[key,tr]=b
                transitions.append(dict(**identity,transition=tr,numerator=int(numer.sum()),denominator=int(denom.sum()),
                    eligible_runs=int((denom>0).sum()),**transition_interval(point,b,boundary=point in [0.,1.])))
        for structure in sorted(block.structure.unique()):
            for family in sorted(block.family.unique()):
                available={a for s,f,a in identities if s==structure and f==family}
                if family=='policy':
                    reference='S0_no_treatment';contrasts={a:{a:1,reference:-1} for a in sorted(available) if a!=reference}
                else:
                    contrasts=dict(FACTORIAL_CONTRASTS)
                    for a,ref in [('N10','F10'),('N11','F11'),('D10','F10'),('I10','F00')]:
                        if a in available:contrasts[a+'-'+ref]={a:1,ref:-1}
                for contrast,terms in contrasts.items():
                    if not set(terms).issubset(available):continue
                    identity=dict(setting=setting,regime=regime,structure=structure,family=family,contrast=contrast)
                    x=sum(c*values[structure,family,a] for a,c in terms.items())
                    b=sum(c*boots[structure,family,a] for a,c in terms.items())
                    for j,metric in enumerate(metrics):effects.append(dict(**identity,metric=metric,**interval(x[:,j].mean(),b[:,j])))
                    if structure!='G0H0C0' and all(('G0H0C0',family,a) in values for a in terms):
                        original=sum(c*values['G0H0C0',family,a] for a,c in terms.items())
                        oldboot=sum(c*boots['G0H0C0',family,a] for a,c in terms.items())
                        for j,metric in enumerate(metrics):dids.append(dict(**identity,metric=metric,
                            **interval((x-original)[:,j].mean(),(b-oldboot)[:,j])))
                    for tr in ['VE','EE']:
                        point=sum(c*prob[(structure,family,a),tr] for a,c in terms.items())
                        bootstrap=sum(c*probboot[(structure,family,a),tr] for a,c in terms.items())
                        boundary=any(prob[(structure,family,a),tr] in [0.,1.] for a in terms)
                        transition_effects.append(dict(**identity,transition=tr,**transition_interval(point,bootstrap,boundary)))
    for name,rows in [('levels',levels),('policy_contrasts',effects),('structural_effect_differences',dids),
                      ('transition_matrix',transitions),('transition_contrasts',transition_effects)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    steps=pd.read_parquet(directory/'simulation/steps.parquet')
    metrics=['knowledge_post','independent_performance_post','engaged','ai_reliance','error_internalization',
             'context_contamination','final_validity','error_severity','distortion_score','ai_origin_share']
    trajectory=steps.groupby(['setting','regime','structure','family','arm','time'])[metrics].agg(['mean','std','count'])
    trajectory.columns=['__'.join(c) for c in trajectory.columns]
    trajectory.reset_index().to_csv(out/'trajectory_summary.csv',index=False)
    boundary=data.groupby(['setting','regime','structure','family','arm']).agg(runs=('seed','count'),
        K_ceiling_runs=('K_ever_hit','sum'),K_first_hit_median=('K_first_hit','median'),
        P_floor_runs=('P_ever_hit','sum'),P_first_hit_median=('P_first_hit','median'))
    boundary.to_csv(out/'boundary_diagnostics.csv')
    planned_tests(data,cfg,out)
    if cfg['kind']=='morris':analyze_morris(data,pd.read_csv(directory/'design.csv'),cfg,out)
    (out/'analysis_metadata.json').write_text(json.dumps(dict(runs=len(data),bootstrap_draws=draws,
        bootstrap_seed=cfg['analysis'].get('bootstrap_seed',2026121102),
        intervals='Whole matched-seed descriptive 95% intervals',
        status='Smoke/exploratory' if cfg['smoke_run'] else cfg['analysis'].get('status','Exploratory')),indent=2))
    print('Analysis complete: '+str(out),flush=True)


def planned_tests(data,cfg,out):
    if cfg['kind']!='confirmation' or cfg['smoke_run']:return
    primary=[];secondary=[]
    for regime,group in data.groupby('regime',sort=True):
        policy=group[group.family.eq('policy')];factorial=group[group.family.eq('factorial')]
        for metric in PRIMARY:
            wide=policy.pivot(index='seed',columns='arm',values=metric)
            primary.append(dict(regime=regime,metric=metric,**paired_mean_test(wide.S2_critic_feedback-wide.S0_no_treatment,6)))
        for name,terms in SECONDARY_CONTRASTS.items():
            for metric in PRIMARY:
                wide=factorial.pivot(index='seed',columns='arm',values=metric)
                secondary.append(dict(regime=regime,contrast=name,metric=metric,
                    **paired_mean_test(sum(c*wide[a] for a,c in terms.items()),42)))
    if len(primary)!=6 or len(secondary)!=42:raise ValueError('Confirmation configuration must retain both planned families')
    for name,rows in [('primary_family6',primary),('secondary_family42',secondary)]:
        frame=pd.DataFrame(rows);frame['p_holm']=holm_adjust(frame.p_value)
        frame.to_csv(out/(name+'.csv'),index=False)


def analyze_morris(data,design,cfg,out):
    from src.analysis.morris import elementary_effects
    contrasts=dict(SECONDARY_CONTRASTS)
    if data.arm.eq('S2_critic_feedback').any():
        reference='S0_no_treatment' if data.arm.eq('S0_no_treatment').any() else 'F00'
        contrasts['original_critic']={'S2_critic_feedback':1,reference:-1}
    seed_rows=[];means=[]
    for name,terms in contrasts.items():
        selected=data[data.arm.isin(terms)]
        for setting,g in selected.groupby('setting',sort=True):
            record=dict(setting=setting,contrast=name)
            for metric in PRIMARY:
                wide=g.pivot(index='seed',columns='arm',values=metric)
                vals=sum(c*wide[a] for a,c in terms.items());record[metric]=vals.mean()
                for seed,value in vals.items():seed_rows.append(dict(setting=setting,contrast=name,seed=seed,metric=metric,value=value))
            for tr in ['VE','EE']:
                rates={a:g[g.arm.eq(a)]['n_'+tr].sum()/g[g.arm.eq(a)]['den_'+tr].sum()
                    if g[g.arm.eq(a)]['den_'+tr].sum() else np.nan for a in terms}
                record['P_'+tr]=sum(c*rates[a] for a,c in terms.items())
            means.append(record)
    means=pd.DataFrame(means).set_index(['setting','contrast'])
    paired=pd.DataFrame(seed_rows).pivot(index=['setting','contrast','seed'],columns='metric',values='value').reset_index()
    effects=elementary_effects(design,means,paired,contrasts=contrasts)
    effects.to_csv(out/'morris_elementary_effects.csv',index=False);means.to_csv(out/'setting_contrasts.csv')
    rng=np.random.default_rng(2026112402);rows=[];signs=[]
    for (contrast,metric,factor),g in effects.groupby(['contrast','metric','factor'],sort=True):
        x=g.elementary_effect.dropna().to_numpy();n=len(x)
        bounds=np.quantile(np.abs(x)[rng.integers(n,size=(2000,n))].mean(axis=1),[.025,.975]) if n else [np.nan,np.nan]
        rows.append(dict(contrast=contrast,metric=metric,factor=factor,finite_trajectories=n,
            mu=float(x.mean()) if n else np.nan,mu_star=float(np.abs(x).mean()) if n else np.nan,
            sigma=float(x.std(ddof=1)) if n>1 else np.nan,ci_low=bounds[0],ci_high=bounds[1],
            mean_seed_noise_se=g.seed_noise_se.mean()))
    for name,g in means.reset_index().groupby('contrast'):
        for metric in PRIMARY+['P_VE','P_EE']:
            x=g[metric].dropna()
            signs.append(dict(contrast=name,metric=metric,finite_settings=len(x),positive=int(x.gt(1e-12).sum()),
                negative=int(x.lt(-1e-12).sum()),zero=int(x.abs().le(1e-12).sum())))
    pd.DataFrame(rows).to_csv(out/'morris_summary.csv',index=False)
    pd.DataFrame(signs).to_csv(out/'morris_sign_summary.csv',index=False)
