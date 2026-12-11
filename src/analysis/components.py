"""Exact index bookkeeping and post-hoc classification diagnostics."""
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from src.metrics.development import preservation_score, productive_expansion_score, co_development_score
from src.metrics.extinction import recovery_probability, co_extinction_risk
from src.metrics.genealogy import reproduction_numbers
from src.metrics.risk import recursive_degradation_risk


RISK = ['concentration','diversity_loss','error','activity','drift','decline','reliance','low_recovery','tail_loss']
DEVELOPMENT = ['valid_survival','alignment','independent_performance','valid_diversity','valid_creativity','utility_gain']
THRESHOLDS = [(v,e) for v in [.5,.6,.7] for e in [.3,.4,.5]]


def component_values(frames, metric):
    events=frames['events']
    cycles=events[events.event_type.eq('interaction_cycle')].sort_values('time')
    first=cycles.iloc[0]
    initial_v=float(first.human_input_validity)
    initial_a=float(first.human_input_alignment)
    baseline_n=cycles.iloc[:5].final_novelty.mean()
    risk=dict(concentration=metric['lineage_concentration'],
        diversity_loss=max(0.,baseline_n-metric['mean_novelty']),
        error=metric['mean_error_severity'],activity=metric['R_E']/(1+metric['R_E']),
        drift=max(0.,initial_a-metric['mean_alignment']),
        decline=max(0.,initial_v-metric['mean_validity']),reliance=metric['human_ai_reliance'],
        low_recovery=1-metric['recovery_probability'],tail_loss=1-metric['tail_idea_survival'])
    development=dict(valid_survival=metric['valid_idea_survival'],alignment=metric['mean_alignment'],
        independent_performance=metric['human_independent_performance'],valid_diversity=metric['valid_diversity'],
        valid_creativity=metric['mean_novelty']*metric['mean_validity']*metric['mean_alignment'],
        utility_gain=float(np.clip(metric['mean_validity']-initial_v+.5,0,1)))
    return {**{'risk_'+k:float(v) for k,v in risk.items()},
            **{'dev_'+k:float(v) for k,v in development.items()}}


def development_from_components(x):
    x=np.clip(np.asarray(x,dtype=float),1e-12,1.)
    return np.exp(np.log(x).mean(axis=-1))


def shapley_development(before,after):
    """Exact six-factor arithmetic score attribution, not causal mediation."""
    before=np.asarray(before,dtype=float)
    after=np.asarray(after,dtype=float)
    if before.shape!=after.shape or before.shape[-1]!=6:
        raise ValueError('Expected matching arrays with six final-axis components')
    contributions=np.zeros_like(before)
    for factor in range(6):
        others=[i for i in range(6) if i!=factor]
        for size in range(6):
            weight=factorial(size)*factorial(5-size)/factorial(6)
            for selected in combinations(others,size):
                state=before.copy()
                state[...,list(selected)]=after[...,list(selected)]
                old=development_from_components(state)
                state[...,factor]=after[...,factor]
                contributions[...,factor]+=weight*(development_from_components(state)-old)
    return contributions


def classify_edges(ideas,validity_threshold,error_threshold):
    keys=ideas.idea_id.to_list()
    if len(set(keys))!=len(keys):
        raise ValueError('Expected unique birth states')
    lookup={key:i for i,key in enumerate(keys)}
    child=np.flatnonzero(ideas.parent_idea_id.notna().to_numpy())
    try:
        parent=np.array([lookup[key] for key in ideas.iloc[child].parent_idea_id])
    except KeyError as exc:
        raise ValueError('Unresolved parent') from exc
    valid=(ideas.validity.to_numpy()>=validity_threshold)&(ideas.error_severity.to_numpy()<error_threshold)
    p,c=valid[parent],valid[child]
    result={}
    for a,b in [('V','V'),('V','E'),('E','V'),('E','E')]:
        eligible=p==(a=='V')
        count=int((eligible&(c==(b=='V'))).sum())
        denominator=int(eligible.sum())
        result.update({f'n_{a}{b}':count,f'den_{a}{b}':denominator,
                       f'P_{a}{b}':count/denominator if denominator else np.nan})
    result['error_time_fraction']=float((~valid[child]).mean())
    return result


def reclassify_final(frames,base,validity_threshold,error_threshold):
    """Change reporting thresholds on fixed trajectories; do not rerun policies."""
    ideas=frames['idea_states']
    snapshot=ideas[ideas.alive.fillna(True)].copy()
    result=reproduction_numbers(snapshot,validity_threshold=validity_threshold,error_threshold=error_threshold)
    survival=float(snapshot.validity.ge(validity_threshold).mean())
    valid=snapshot[snapshot.validity.ge(validity_threshold)]
    diversity=float(pdist(valid[['novelty','alignment','validity']].to_numpy()).mean()/np.sqrt(3)) if len(valid)>1 else 0.
    humans=frames['human_states']
    human=humans[humans.state_phase.eq('post')].sort_values('time').iloc[-1]
    recovery=recovery_probability(valid_reproduction=result['R_V'],error_reproduction=result['R_E'],
        lineage_diversity=base['effective_lineage_diversity'],verification_capacity=float(human.verification),
        external_input_capacity=base['source_independence'])
    components=component_values(frames,base)
    preservation=preservation_score(valid_survival=survival,intention_survival=base['mean_alignment'],
        independent_human_performance=base['human_independent_performance'])
    expansion=productive_expansion_score(valid_diversity=diversity,
        valid_creativity=components['dev_valid_creativity'],utility_gain=components['dev_utility_gain'])
    risk=recursive_degradation_risk(lineage_concentration=base['lineage_concentration'],
        diversity_loss=components['risk_diversity_loss'],error_persistence_value=base['mean_error_severity'],
        error_reproduction=result['R_E'],intention_drift=components['risk_drift'],
        performance_decline=components['risk_decline'],human_reliance=base['human_ai_reliance'],
        recovery_probability_value=recovery,tail_survival=base['tail_idea_survival'])
    return dict(**result,NER=result['R_V']-result['R_E'],recursive_degradation_risk=risk,
                co_development_score=co_development_score(preservation,expansion),
                **classify_edges(ideas,validity_threshold,error_threshold))
