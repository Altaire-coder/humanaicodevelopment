"""Portable trial orchestration around the preserved numerical engine."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
import src.environment.interaction_loop as loop
from src.experiments.design import BASE,FACTORS,DEFAULT_SCENARIOS
from src.experiments.scheduled import run_setting
import src.experiments.scheduled as scheduled_module
from src.experiments.policies import run_policy
from src.experiments.learning_rules import update,REFERENCE
from src.experiments.metrics import compute_metrics_from_frames
from src.analysis.components import classify_edges,reclassify_final


def run_trial(*,regime,parameters,arm,seed,structure=REFERENCE,kind='scheduled',steps=100,
              setting=-1,threshold_grid=False,scenario_directory=None):
    unknown=set(parameters)-set(FACTORS)
    if unknown:raise ValueError('Unsupported experiment parameters: '+', '.join(sorted(unknown)))
    parameters=dict(BASE,**parameters);trace=[]
    original_feedback=loop.apply_critic_feedback
    effective_arm='F10' if arm in ['D10','I10'] else arm
    if arm=='D10':parameters['critic_validity_multiplier']=0.
    if arm=='I10':parameters['critic_novelty_multiplier']=0.
    def feedback(response,**kw):
        if arm=='I10':
            result=dict(response);result['validity']=float(np.clip(response['validity']+.1*kw['critic_strength'],0,1))
            return result
        return original_feedback(response,**kw)
    def updater(**kw):return update(**kw,structure=structure,trace=trace)
    if scenario_directory is None:scenario_directory=Path(__file__).parent/'scenarios'
    paths={key:str(Path(scenario_directory)/Path(value).name) for key,value in DEFAULT_SCENARIOS.items()}
    with patch.dict(DEFAULT_SCENARIOS,paths),patch.object(scheduled_module,'SCHEDULE',list(range(10,steps,5))),patch.object(loop,'update_interaction_state',updater),patch.object(loop,'apply_critic_feedback',feedback):
        if kind=='policy':row,frames=run_policy(parameters,arm,seed,steps=steps)
        else:row,frames=run_setting(parameters,effective_arm,seed,steps=steps,return_frames=True)
    cycles=frames['events'][frames['events'].event_type.eq('interaction_cycle')].sort_values('time')
    state=pd.DataFrame(trace)
    columns=['time','human_action','human_input_validity','ai_output_validity','final_validity',
             'final_novelty','alignment','error_severity','distortion_score','ai_origin_share','error_corrected']
    state=state.merge(cycles[columns],on='time',validate='one_to_one')
    for table,columns in [('human_states',['ai_reliance','error_internalization']),
                          ('local_ai_states',['context_contamination','memory_strength'])]:
        post=frames[table][frames[table].state_phase.eq('post')]
        state=state.merge(post[['time']+columns],on='time',validate='one_to_one')
    initial_r=float(frames['human_states'].query("state_phase == 'pre'").sort_values('time').ai_reliance.iloc[0])
    state['recursive_ai_input_share']=np.clip(parameters['ai_reuse_ratio']*np.r_[initial_r,state.ai_reliance.to_numpy()[:-1]],0,1)
    support=set(t for t in range(10,steps,5)) if kind!='policy' and arm in ['F01','F11','N11'] else set()
    events=frames['events'];critic=set(events.loc[events.event_type.eq('critic_feedback'),'time'].astype(int))
    reset=set(events.loc[events.event_type.eq('context_reset'),'time'].astype(int))
    state['critic_delivered']=state.time.isin(critic);state['verification_support_delivered']=state.time.isin(support)
    state['context_reset_delivered']=state.time.isin(reset)
    state['verification_effective']=parameters['verification']+state.verification_support_delivered*np.minimum(.25,1-parameters['verification'])
    below=state.ai_output_validity.lt(.6);accepted=state.human_action.eq('accept')
    row.update(arm=arm,regime=regime,structure=structure,seed=seed,setting=setting,
        family='policy' if kind=='policy' else 'factorial',support_events=len(support),critic_events=len(critic),
        reset_events=len(reset),critic_event_steps=json.dumps(sorted(critic)),support_event_steps=json.dumps(sorted(support)),
        below_threshold_responses=int(below.sum()),unverified_acceptances=int((below&accepted).sum()),
        engagement_fraction=float(state.engaged.mean()),output_AI_share=float(state.ai_origin_share.mean()),
        reliance_final=float(state.ai_reliance.iloc[-1]),contamination_final=float(state.context_contamination.iloc[-1]))
    for prefix,variable in [('K','knowledge'),('P','independent_performance')]:
        initial=float(state[variable+'_pre'].iloc[0]);final=float(state[variable+'_post'].iloc[-1])
        row.update({variable+'_initial':initial,variable+'_final':final,variable+'_change':final-initial,
                    variable+'_mean':float(state[variable+'_post'].mean())})
        for term in ['gain','loss','clip']:row[prefix+'_'+term+'_sum']=float(state[prefix+'_'+term].sum())
        np.testing.assert_allclose(final-initial,row[prefix+'_gain_sum']-row[prefix+'_loss_sum']+row[prefix+'_clip_sum'],atol=1e-12)
    for prefix,variable,bound in [('K','knowledge',1.),('P','independent_performance',0.)]:
        hit=np.isclose(state[variable+'_post'],bound,atol=1e-12,rtol=0)
        row[prefix+'_ever_hit']=int(hit.any());row[prefix+'_first_hit']=float(state.loc[hit,'time'].min()) if hit.any() else np.nan
    row['K_upper_discard_sum']=float((-state.K_clip.clip(upper=0)).sum())
    row['P_lower_reflection_sum']=float(state.P_clip.clip(lower=0).sum())
    for action in ['accept','verify','correct','challenge','reject','explore']:
        row['action_'+action]=float(state.human_action.eq(action).mean())
    row['error_time_fraction']=float((state.final_validity.lt(.6)|state.error_severity.ge(.4)).mean())
    row['error_ever']=int(row['error_time_fraction']>0)
    for label,early in [('reference',(0,19)),('post',(20,39))]:
        for metric,column in [('burden','error_severity'),('validity','final_validity'),('performance','independent_performance_post')]:
            a=state.loc[state.time.between(*early),column];b=state.loc[state.time.between(steps-20,steps-1),column]
            complete=len(a)==20 and len(b)==20 and early[1]<steps-20
            row[label+'_'+metric+'_early']=float(a.mean()) if complete else np.nan
            row[label+'_'+metric+'_late']=float(b.mean()) if complete else np.nan
            row[label+'_'+metric+'_change']=float(b.mean()-a.mean()) if complete else np.nan
    row['validity_late_minus_early']=row['reference_validity_change']
    row['error_burden_late_minus_early']=row['reference_burden_change']
    identity={key:row[key] for key in ['setting','structure','regime','family','arm','seed']}
    for key,value in identity.items():state[key]=value
    ideas=frames['idea_states'].copy()
    for key,value in identity.items():ideas[key]=value
    final=compute_metrics_from_frames(frames,final_only=True).iloc[0].to_dict()
    classifications=[]
    grid=[(v,e) for v in [.5,.6,.7] for e in [.3,.4,.5]] if threshold_grid else [(.6,.4)]
    for v,e in grid:
        result=reclassify_final(frames,final,v,e) if threshold_grid else classify_edges(ideas,v,e)
        classifications.append(dict(**identity,validity_threshold=v,error_threshold=e,
            co_development_score=result.get('co_development_score',row['co_development_score']),
            mean_error_severity=row['mean_error_severity'],
            **{k:value for k,value in result.items() if k.startswith(('n_','den_','P_'))}))
    legacy=dict(**identity,**{k:final[k] for k in ['recursive_degradation_risk','R_E','R_V','NER','recovery_probability']})
    return row,state,ideas,pd.DataFrame(classifications),legacy,frames
