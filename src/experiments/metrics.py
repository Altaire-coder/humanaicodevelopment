"""Frame-to-metric conversion using the unchanged baseline definitions."""
from src.metrics.pipeline import MetricsPipelineConfig,compute_run_metrics

def compute_metrics_from_frames(frames,*,final_only=False):
    names=('events','idea_states','human_states','ai_states','platform_states')
    return compute_run_metrics(**{name:frames[name] for name in names},
        config=MetricsPipelineConfig(show_progress=False),final_only=final_only)
