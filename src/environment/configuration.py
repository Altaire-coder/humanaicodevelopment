"""One explicit scenario-to-model configuration path for research runs."""
from dataclasses import fields, replace
import math

from .model import RecursiveModelConfig

ALIASES = {
    'verification': 'human_verification', 'sycophancy': 'ai_sycophancy',
    'confidence_calibration': 'ai_confidence_calibration',
    'ai_reuse_ratio': 'ai_feedback_reuse', 'retraining_interval': 'platform_update_interval',
}
SCENARIO_CONTROLS = {
    'ai_reuse_ratio': 'interaction.ai_reuse_ratio',
    'context_reset_strength': 'interaction.context_reset_strength',
    'preserve_verified_summary': 'interaction.preserve_verified_summary',
    'reset_threshold': 'interaction.trigger.threshold_value',
    'reset_cooldown': 'interaction.trigger.cooldown',
    'intervention_start_time': 'interaction.trigger.start_time',
    'intervention_interval': 'interaction.trigger.interval',
    'human_data_injection_time': 'interaction.trigger.start_time',
    'retraining_interval': 'platform.update_interval',
    'platform_learning_enabled': 'platform.learning_enabled',
    'platform_learning_rate': 'platform.learning_rate',
    'platform_interaction_sampling_rate': 'platform.interaction_sampling_rate',
}
MODEL_FIELDS = {f.name for f in fields(RecursiveModelConfig)} - {
    'num_steps', 'seed', 'run_id', 'scenario_id', 'human_id', 'ai_id',
    'platform_id', 'model_id', 'lineage_id',
}


def validate_controls(controls=None):
    controls = dict(controls or {})
    unsupported = set(controls) - MODEL_FIELDS - set(ALIASES) - set(SCENARIO_CONTROLS) - {'max_interventions'}
    if unsupported:
        raise ValueError(f'Unsupported controls: {sorted(unsupported)}. human_accuracy is not human_knowledge; mutation_rate is not implemented.')
    resolved = {}
    for key, value in controls.items():
        if key == 'max_interventions':
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError('max_interventions must be a nonnegative integer or None')
            continue
        if value is None:
            raise ValueError(f'{key} cannot be None')
        target = ALIASES.get(key, key)
        if target in resolved and resolved[target] != value:
            raise ValueError(f'Conflicting controls for {target}')
        resolved[target] = value
        if key in {'retraining_interval','platform_update_interval','intervention_interval'}:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{key} must be a positive integer')
        elif key in {'reset_cooldown','intervention_start_time','human_data_injection_time'}:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{key} must be a nonnegative integer')
        elif key in {'platform_learning_enabled','preserve_verified_summary'}:
            if not isinstance(value, bool):
                raise ValueError(f'{key} must be boolean')
        elif not isinstance(value, (int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{key} must be finite and in [0,1]')
    return controls


def _replace_path(obj, path, value):
    first, *rest = path.split('.')
    if not hasattr(obj, first):
        raise ValueError(f'Unsupported scenario field: {path}')
    return replace(obj, **{first: _replace_path(getattr(obj, first), '.'.join(rest), value) if rest else value})


def configure_scenario(scenario, controls=None):
    controls = validate_controls(controls)
    for key, value in controls.items():
        if key in {'reset_threshold','reset_cooldown','context_reset_strength','preserve_verified_summary'} and scenario.interaction.action != 'context_reset':
            raise ValueError(f'{key} requires a context_reset scenario')
        if key == 'human_data_injection_time' and scenario.interaction.action != 'human_data_injection':
            raise ValueError('human_data_injection_time requires a human_data_injection scenario')
        if key in SCENARIO_CONTROLS:
            scenario = _replace_path(scenario, SCENARIO_CONTROLS[key], value)
    scenario.validate()
    return scenario


def build_scenario_config(scenario, *, run_id, steps, seed, controls=None):
    controls = validate_controls(controls)
    scenario = configure_scenario(scenario, controls)
    if steps < 1:
        raise ValueError('steps must be positive')
    values = dict(num_steps=steps, seed=seed, run_id=run_id, scenario_id=scenario.id,
                  ai_feedback_reuse=scenario.interaction.ai_reuse_ratio,
                  platform_learning_enabled=scenario.platform.learning_enabled,
                  platform_update_interval=scenario.platform.update_interval,
                  platform_interaction_sampling_rate=scenario.platform.interaction_sampling_rate,
                  platform_learning_rate=scenario.platform.learning_rate)
    for key, value in controls.items():
        target = ALIASES.get(key,key)
        if target in MODEL_FIELDS:
            values[target] = value
    return RecursiveModelConfig(**values)
