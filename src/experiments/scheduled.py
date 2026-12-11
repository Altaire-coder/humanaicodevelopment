"""Fixed-schedule critic and verification experiments."""
from dataclasses import asdict,replace
from unittest.mock import patch
import json
import numpy as np
from src.environment import run_recursive_interaction
import src.environment.interaction_loop as loop
from src.environment.configuration import build_scenario_config
from src.scenarios import load_scenario,ScenarioRuntime
from src.scenarios.models import TriggerPolicy
from src.experiments.metrics import compute_metrics_from_frames
from src.analysis.components import classify_edges,component_values
from src.experiments.design import BASE,FACTORS,FACTORIAL,SCHEDULE,DEFAULT_SCENARIOS
def response_with_weights(global_ai, local_ai, human_input, previous_idea, rng, memory_coefficient=.2):
    if memory_coefficient == .2:
        return ORIGINAL_RESPONSE(global_ai, local_ai, human_input, previous_idea, rng)
    clip = lambda x: float(np.clip(x, 0., 1.))
    memory = clip(local_ai.memory_strength)
    own = (1-memory_coefficient) * (.55/.80)
    incoming = (1-memory_coefficient) * (.25/.80)
    validity = clip(rng.normal(own * global_ai.accuracy * (1-local_ai.context_contamination)
        + incoming * human_input['validity'] + memory_coefficient * previous_idea['validity'] * memory, .08))
    novelty = clip(rng.normal(own * global_ai.novelty_capacity * global_ai.creativity_setting
        + incoming * human_input['novelty'] + memory_coefficient * previous_idea['novelty'] * memory, .09))
    alignment = clip(.50 * global_ai.alignment + .30 * human_input['alignment']
        + .20 * previous_idea['alignment'] * memory - .20 * local_ai.context_contamination)
    agreement = clip(global_ai.sycophancy + .40 * global_ai.personalization + .20 * human_input['validity'])
    confidence = clip(validity * global_ai.confidence_calibration
        + (1-global_ai.confidence_calibration) + rng.normal(0., .02))
    return dict(validity=validity, novelty=novelty, alignment=alignment,
                agreement=agreement, confidence=confidence)

ORIGINAL_RESPONSE = loop._generate_ai_response

def run_setting(parameters, arm, seed, steps=100, return_frames=False):
    critic, verification, bonus = FACTORIAL[arm]
    controls = {k: parameters[k] for k in FACTORS if k not in {
        'response_memory_coefficient', 'critic_validity_multiplier', 'critic_novelty_multiplier'}}
    scenario = load_scenario(DEFAULT_SCENARIOS['S2_critic_feedback' if critic else 'S0_no_treatment'])
    if critic:
        scenario = replace(scenario, interaction=replace(scenario.interaction,
            trigger=TriggerPolicy(type='periodic', start_time=10, interval=5, cooldown=5)))
    config = build_scenario_config(scenario, run_id=f'global_{arm}_{seed}', steps=steps, seed=seed, controls=controls)
    original_interaction = loop.run_interaction
    original_feedback = loop.apply_critic_feedback
    deliveries = []

    def evaluate(**kwargs):
        if verification and int(kwargs['time']) in SCHEDULE:
            value = min(1., kwargs['config'].human_verification + .25)
            kwargs['config'] = replace(kwargs['config'], human_verification=value)
            deliveries.append((int(kwargs['time']), value))
        return original_interaction(**kwargs)

    def feedback(ai_output, **kwargs):
        result = original_feedback(ai_output, **kwargs)
        result['validity'] = float(np.clip(ai_output['validity']
            + .1 * kwargs['critic_strength'] * parameters['critic_validity_multiplier'], 0., 1.))
        direct = (.25 * kwargs['critic_strength'] + .20 * kwargs['counterfactual_strength'])
        result['novelty'] = float(np.clip(ai_output['novelty']
            + (direct * parameters['critic_novelty_multiplier'] if bonus else 0.), 0., 1.))
        return result

    def response(*args):
        return response_with_weights(*args, memory_coefficient=parameters['response_memory_coefficient'])

    with patch.object(loop, 'run_interaction', evaluate), patch.object(loop, 'apply_critic_feedback', feedback), \
            patch.object(loop, '_generate_ai_response', response):
        frames = run_recursive_interaction(config, scenario_runtime=ScenarioRuntime(scenario)).as_frames()
    cycles = frames['events'].query("event_type == 'interaction_cycle'").sort_values('time')
    final = compute_metrics_from_frames(frames, final_only=True).iloc[0].to_dict()
    parts = component_values(frames, final)
    np.testing.assert_allclose(cycles.error_severity,
        .65*(1-cycles.final_validity)+.35*cycles.distortion_score, atol=1e-12)
    assert frames['human_states'].verification.eq(controls['verification']).all()
    assert len(deliveries) == (len([x for x in SCHEDULE if x < steps]) if verification else 0)
    if critic:
        assert frames['events'].loc[frames['events'].event_type.eq('critic_feedback'), 'time'].tolist() == [x for x in SCHEDULE if x < steps]
    row = dict(arm=arm, seed=seed, co_development_score=final['co_development_score'],
        mean_error_severity=float(cycles.error_severity.mean()), mean_validity=float(cycles.final_validity.mean()),
        mean_distortion=float(cycles.distortion_score.mean()),
        validity_late_minus_early=float(cycles.final_validity.iloc[-20:].mean()-cycles.final_validity.iloc[:20].mean()),
        error_burden_late_minus_early=float(cycles.error_severity.iloc[-20:].mean()-cycles.error_severity.iloc[:20].mean()),
        **{k:v for k,v in parts.items() if k.startswith('dev_')},
        **classify_edges(frames['idea_states'], .6, .4),
        critic_events=int(frames['events'].event_type.eq('critic_feedback').sum()),
        support_events=len(deliveries), effective_configuration=json.dumps(asdict(config), sort_keys=True))
    return (row, frames) if return_frames else row
