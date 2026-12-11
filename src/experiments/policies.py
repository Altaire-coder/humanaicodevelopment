"""Original triggered intervention policies."""
from dataclasses import asdict
from unittest.mock import patch
import json
import numpy as np
from src.environment import run_recursive_interaction
import src.environment.interaction_loop as loop
from src.environment.configuration import build_scenario_config
from src.scenarios import load_scenario,ScenarioRuntime
from src.experiments.metrics import compute_metrics_from_frames
from src.analysis.components import classify_edges,component_values
from src.experiments.design import FACTORS,DEFAULT_SCENARIOS
from src.experiments.scheduled import response_with_weights
def run_policy(parameters,arm,seed,steps=100):
    controls={k:parameters[k] for k in FACTORS if k not in {
        'response_memory_coefficient','critic_validity_multiplier','critic_novelty_multiplier'}}
    scenario=load_scenario(DEFAULT_SCENARIOS[arm])
    config=build_scenario_config(scenario,run_id=f'original_S2_{seed}',steps=steps,seed=seed,controls=controls)
    original=loop.apply_critic_feedback
    def feedback(ai_output,**kwargs):
        result=original(ai_output,**kwargs)
        result['validity']=float(np.clip(ai_output['validity']+.1*kwargs['critic_strength']*parameters['critic_validity_multiplier'],0,1))
        result['novelty']=float(np.clip(ai_output['novelty']+(.25*kwargs['critic_strength']+.20*kwargs['counterfactual_strength'])*parameters['critic_novelty_multiplier'],0,1))
        return result
    def response(*args):
        return response_with_weights(*args,memory_coefficient=parameters['response_memory_coefficient'])
    with patch.object(loop,'apply_critic_feedback',feedback),patch.object(loop,'_generate_ai_response',response):
        frames=run_recursive_interaction(config,scenario_runtime=ScenarioRuntime(scenario)).as_frames()
    cycles=frames['events'].query("event_type == 'interaction_cycle'")
    final=compute_metrics_from_frames(frames,final_only=True).iloc[0].to_dict()
    parts=component_values(frames,final)
    row=dict(arm=arm,seed=seed,co_development_score=final['co_development_score'],
        mean_error_severity=float(cycles.error_severity.mean()),mean_validity=float(cycles.final_validity.mean()),
        mean_distortion=float(cycles.distortion_score.mean()),
        **{k:v for k,v in parts.items() if k.startswith('dev_')},**classify_edges(frames['idea_states'],.6,.4),
        critic_events=int(frames['events'].event_type.eq('critic_feedback').sum()),
        effective_configuration=json.dumps(asdict(config),sort_keys=True))
    return row,frames
